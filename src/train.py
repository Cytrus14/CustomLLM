import itertools
import math
import random
from pathlib import Path
from typing import Optional, TypedDict
import torch
import torch.nn.functional as F
from functools import partial
from torch import Tensor, optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.amp import autocast
from tokenizers import Tokenizer
from tqdm import tqdm
from src.data_utils import CorpusDataset, ConcatIterableDataset
from src.transformer_model import TransformerModel, ModelConfig
from src.utils import generate, get_param_count

torch.set_printoptions(precision=5, sci_mode=False)


class EvalData(TypedDict):
    input: list[Tensor]
    target: list[Tensor]


def seed_init_fn(_, rng_seed):
    random.seed(rng_seed)


class TrainingCheckpoint(TypedDict):
    model_state_dict: dict
    optim_state_dict: dict
    lr_sched_state_dict: dict
    current_step: int
    batch_size: int
    epoch: int
    train_loss: dict[int, float]
    val_loss: dict[int, float]
    lr_hist: dict[int, float]
    eval_batch_count: int
    rng_seed: int


cfg: ModelConfig = {
    "vocab_size": 8192,
    "context_length": 1024,
    "rope_frequency": 10_000,
    "d_model": 768,
    "d_attn": 1024,
    "d_ff": 2304,
    "num_heads": 8,
    "num_kv_heads": 4,
    "num_trf_blocks": 18,
    "drop_rate": 0.01,
    "attn_bias": False,
    "ff_bias": False,
}


BATCH_SIZE = 12
EVAL_BATCH_COUNT = 4  # Number of batches used in validation
EPOCHS = 1
START_LR = 1e-6
PEAK_LR = 3e-4
START_LR = 1e-4
PEAK_LR = 1e-4
WARMUP_STEPS = 10_000
ANNEALING_STEPS = 500_000
EVAL_STEPS = 2000
SAVE_STEPS = 10_000
WEIGHT_DECAY = 0.01


device = "cuda" if torch.cuda.is_available() else "cpu"


def lambda_lr(
    current_step: int,
    total_steps: int,
    warmup_steps: int,
    annealing_steps: int,
    start_lr: float,
    peak_lr: float,
):
    if start_lr <= 0:
        raise ValueError("start_lr must be greater than 0.0!")
    lr_ratio = peak_lr / start_lr
    # Warmup phase
    if current_step < warmup_steps and warmup_steps > 0:
        return 1 + (lr_ratio - 1) * (current_step / warmup_steps)
    # Stable phase
    elif current_step < (total_steps - annealing_steps):
        return lr_ratio
    # Annealing phase
    else:
        stable_steps = total_steps - annealing_steps - warmup_steps
        annealing_progress = (current_step - warmup_steps - stable_steps + 1) / (
            total_steps - warmup_steps - stable_steps
        )
        return 1 + (lr_ratio - 1) * 0.5 * (1 + math.cos(math.pi * annealing_progress))


def compute_loss(model: TransformerModel, eval_data: EvalData):
    total_loss = 0.0
    batch_count = len(eval_data["input"])
    model.eval()
    with torch.no_grad():
        for input, target in zip(eval_data["input"], eval_data["target"]):
            logits = model(input)
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
            total_loss += loss.item()
    model.train()
    return total_loss / batch_count


def collate_fn_custom(batch: Tensor, pad_token_id=3, ignore_index=-100, device="cpu"):
    batch_max_len = max([len(row) + 1 for row in batch])
    input_lst = []
    target_lst = []
    for row in batch:
        new_row = list(row) + [pad_token_id]
        new_row += [pad_token_id] * (batch_max_len - len(new_row))

        input = torch.tensor(new_row[:-1])
        target = torch.tensor(new_row[1:])

        loss_mask = target == pad_token_id
        mask_ids = torch.nonzero(loss_mask).squeeze()
        if mask_ids.numel() > 1:
            target[mask_ids[1:]] = ignore_index

        input_lst.append(input)
        target_lst.append(target)

    input_tensor = torch.stack(input_lst).to(device)
    target_tensor = torch.stack(target_lst).to(device)
    return input_tensor, target_tensor


def create_eval_subset(data_loader: DataLoader, batch_count: int) -> EvalData:
    input_lst = []
    target_lst = []
    for batch_idx, (input, target) in enumerate(data_loader):
        if batch_idx == batch_count:
            break
        input_lst.append(input)
        target_lst.append(target)
    eval_data: EvalData = {
        "input": input_lst,
        "target": target_lst,
    }
    return eval_data


if __name__ == "__main__":

    resume_checkpoint: Optional[TrainingCheckpoint] = None
    # resume_checkpoint = torch.load("checkpoints/checkpoint_10_000.pth")
    if resume_checkpoint:
        rng_seed = resume_checkpoint["rng_seed"]
    else:
        rng_seed = random.randint(0, 2**64 - 1)

    random.seed(rng_seed)
    torch.manual_seed(rng_seed)

    collate_fn_custom_configured = partial(
        collate_fn_custom, pad_token_id=3, ignore_index=-100, device=device
    )

    tokenizer = Tokenizer.from_file("tokenizer.json")

    # tokenizer.post_processor = TemplateProcessing(
    #     single="$A",
    #     pair="$A $B <|eos|>",
    #     special_tokens=[("<|bos|>", 1), ("<|eos|>", 2)],
    # )
    model = TransformerModel(cfg)

    if resume_checkpoint:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
    model.to(device)
    # print(f"{get_param_count(model):,}")

    fine_web_dataset = CorpusDataset(
        Path("/media/luksdrive2/LLMTrainingData/fineweb/10BT/train"),
        shuffle=True,
        tokenizer=tokenizer,
        max_tokens=cfg["context_length"],
    )
    fine_web_dataset._effective_corpus_sample_count = 20_558_568
    wikipedia_dataset = CorpusDataset(
        Path("/media/luksdrive2/LLMTrainingData/wikipedia/20231101.en"),
        shuffle=True,
        tokenizer=tokenizer,
        max_tokens=cfg["context_length"],
    )
    wikipedia_dataset._effective_corpus_sample_count = 9_733_942
    combined_train_dataset = ConcatIterableDataset(
        [fine_web_dataset, wikipedia_dataset]
    )
    total_train_sample_count = fine_web_dataset.get_corpus_sample_count(
        tokenizer
    ) + wikipedia_dataset.get_corpus_sample_count(tokenizer)
    total_steps = math.floor(total_train_sample_count / BATCH_SIZE)

    validation_dataset = CorpusDataset(
        Path("/media/luksdrive2/LLMTrainingData/fineweb/10BT/val"),
        shuffle=False,
        tokenizer=tokenizer,
        max_tokens=cfg["context_length"],
    )

    train_data_loader = DataLoader(
        combined_train_dataset,
        batch_size=BATCH_SIZE,
        num_workers=1,
        collate_fn=collate_fn_custom_configured,
        drop_last=True,
        worker_init_fn=partial(seed_init_fn, rng_seed),
    )
    validation_data_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        num_workers=1,
        collate_fn=collate_fn_custom_configured,
        drop_last=False,
    )

    # If a resume_checkpoint is provided, use the same number of eval batches as in
    # the checkpoint for consistency
    eval_batch_count = (
        round(
            resume_checkpoint["eval_batch_count"]
            * resume_checkpoint["batch_size"]
            / BATCH_SIZE
        )
        if resume_checkpoint
        else EVAL_BATCH_COUNT
    )
    eval_train_data = create_eval_subset(train_data_loader, eval_batch_count)
    eval_val_data = create_eval_subset(validation_data_loader, eval_batch_count)

    resume_step = None
    if resume_checkpoint:
        # Calculate the current dataloader step. Account for a potential change in batch size
        resume_step = round(
            resume_checkpoint["current_step"]
            * resume_checkpoint["batch_size"]
            / BATCH_SIZE
        )
        train_data_loader = itertools.islice(train_data_loader, resume_step, None)

    optim = torch.optim.AdamW(
        model.parameters(), lr=START_LR, weight_decay=WEIGHT_DECAY
    )
    if resume_checkpoint:
        optim.load_state_dict(resume_checkpoint["optim_state_dict"])

    lambda_lr_conf = partial(
        lambda_lr,
        total_steps=total_steps,
        warmup_steps=WARMUP_STEPS,
        annealing_steps=ANNEALING_STEPS,
        start_lr=START_LR,
        peak_lr=PEAK_LR,
    )
    lr_sched = LambdaLR(optim, lambda_lr_conf)
    if resume_checkpoint:
        lr_sched.load_state_dict(resume_checkpoint["lr_sched_state_dict"])

    lr_hist = resume_checkpoint["lr_hist"] if resume_checkpoint else {}
    train_loss = resume_checkpoint["train_loss"] if resume_checkpoint else {}
    val_loss = resume_checkpoint["val_loss"] if resume_checkpoint else {}
    current_step = resume_step if resume_step else 0
    model.train()
    for epoch in tqdm(
        range(resume_checkpoint["epoch"] if resume_checkpoint else 0, EPOCHS),
        disable=True,
    ):
        for input, target in tqdm(
            train_data_loader,
            # zip(eval_train_data["input"], eval_train_data["target"]),
            initial=current_step,
            total=total_steps,
            leave=True,
            disable=False,
        ):
            optim.zero_grad()
            # NOTE: Feed-forward layers are casted to flaot32
            with autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(input)
                loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
                # Save current learning rate
                for pg in optim.param_groups:
                    lr_hist[current_step] = pg["lr"]
            loss.backward()
            # Use gradient clipping after the warm-up phase
            if current_step > WARMUP_STEPS:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optim.step()
            lr_sched.step()

            # Compute train and validaton loss
            if current_step % EVAL_STEPS == 0:
                with autocast(device_type=device, dtype=torch.bfloat16):
                    train_loss[current_step] = compute_loss(model, eval_train_data)
                    val_loss[current_step] = compute_loss(model, eval_val_data)
                    # Temp test
                    # tqdm.write("######")
                    # tqdm.write(tokenizer.decode(input[0].tolist()))
                    # tqdm.write(str(input[0].tolist()))
                    # tqdm.write("######")
                    # tqdm.write(str(target[0].tolist()))
                    # tqdm.write("######")
                    # tqdm.write("##########")
                    # tqdm.write(
                    #     tokenizer.decode(
                    #         generate(
                    #             input[0][:50].unsqueeze(dim=0),
                    #             model,
                    #             max_new_tokens=10,
                    #             context_size=cfg["context_length"],
                    #         )
                    #         .squeeze()
                    #         .tolist()
                    #     )
                    # )
                    # model.train()
                    tqdm.write(
                        f"Current Batch Loss: {loss.item():.03f}\t Train Loss: {train_loss[current_step]:.03f}\tValidation Loss: {val_loss[current_step]:.03f}"
                    )

            # Save a model checkpoint every SAVE_STEPS steps or after the final step
            if (
                current_step % SAVE_STEPS == 0 and current_step != 0
            ) or current_step == total_steps:
                checkpoint: TrainingCheckpoint = {
                    "model_state_dict": model.state_dict(),
                    "optim_state_dict": optim.state_dict(),
                    "lr_sched_state_dict": lr_sched.state_dict(),
                    "current_step": current_step,
                    "batch_size": BATCH_SIZE,
                    "eval_batch_count": EVAL_BATCH_COUNT,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "lr_hist": lr_hist,
                    "rng_seed": rng_seed,
                }
                torch.save(checkpoint, f"checkpoints/checkpoint_{current_step:_}.pth")
            current_step += 1
