import torch
from tokenizers import Tokenizer
from src.utils import generate
from src.transformer_model import TransformerModel
from src.train import TrainingCheckpoint, cfg

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = Tokenizer.from_file("tokenizer.json")
model = TransformerModel(cfg)
checkpoint: TrainingCheckpoint = torch.load(
    "checkpoints_ff_kaiming_normal/checkpoint_30_000.pth"
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
prompt = "Hello, I am"
enc_prompt = (
    torch.Tensor(tokenizer.encode(prompt).ids)
    .unsqueeze(dim=0)
    .to(torch.int32)
    .to(device)
)
print(enc_prompt)
enc_response = generate(
    enc_prompt,
    model,
    max_new_tokens=128,
    context_size=cfg["context_length"],
)
response = tokenizer.decode(enc_response.squeeze().tolist())
print(response)
