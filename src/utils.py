import json
import math
import numpy
import torch
import matplotlib.pyplot as plt
from src.transformer_model import TransformerModel


def generate(
    encoded_input: torch.Tensor,
    model: TransformerModel,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 1.0,
    top_k: int = 25,
    eos_id: int = 2,
):
    model.eval()
    x = encoded_input[:, -context_size:]
    for i in range(max_new_tokens):
        x = x[:, -context_size:]
        with torch.no_grad():
            logits = model(x)
        logits = logits[:, -1, :]
        # select top-k vocab tokens
        top_logits, _ = torch.topk(logits, top_k)
        threshold_val = top_logits[:, -1]
        torch.where(
            condition=logits < threshold_val,
            input=torch.tensor(float("-inf")).to(logits.device),
            other=logits,
        )
        if temperature > 0.0:
            logits = logits / temperature
            prob = torch.softmax(logits, dim=-1)
            pred_token = torch.multinomial(prob, num_samples=1)
        else:
            pred_token = torch.argmax(logits, dim=-1, keepdim=True)

        if pred_token.item() == eos_id:
            break
        x = torch.concat((x, pred_token), dim=1)

    return x


def tensor_has_inf_or_nan(t: torch.Tensor):
    return torch.isinf(t).any().item() or torch.isnan(t).any().item()


def tensor_inf_count(t: torch.Tensor):
    return torch.sum(torch.isinf(t))


def tensor_nan_count(t: torch.Tensor):
    return torch.sum(torch.isnan(t))


def loss_is_inf_or_nan(loss: float):
    return math.isnan(loss) or math.isinf(loss)


def get_param_count(model: TransformerModel):
    return sum([p.numel() for p in model.parameters() if p.requires_grad])


def grad_inf_nan_count(model: TransformerModel):
    inf_count = 0
    nan_count = 0
    for _, param in model.named_parameters():
        if param.grad is None:
            continue
        if tensor_has_inf_or_nan(param.grad):
            inf_count += tensor_inf_count(param.grad)
            nan_count += tensor_nan_count(param.grad)
    print(f"Inf param count: {inf_count:,}")
    print(f"Nan param count: {nan_count:,}")


def grad_stats(model: TransformerModel):
    stats = {}
    for name, param in model.named_parameters():
        if param.grad is None:
            stats[name] = {"grad_norm": 0.0, "grad_max": 0.0}
        else:
            g = param.grad.cpu()
            stats[name] = {
                "grad_norm": g.norm().item(),
                "grad_max": g.abs().max().item(),
            }
    top = sorted(stats.items(), key=lambda x: x[1]["grad_norm"], reverse=True)[:10]
    for name, s in top:
        print(name, s)


def dump_grads(model: TransformerModel, step: int):
    grads_dict = {}
    numpy.set_printoptions(suppress=True)
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        else:
            g_numpy = param.flatten().detach().cpu().numpy()
            g_numpy = numpy.random.choice(
                g_numpy, min(10**5, len(g_numpy)), replace=False
            )
            grads_dict[name] = g_numpy.tolist()
    with open(f"debug_figs/param_step_{step}.json", "w") as file:
        json.dump(grads_dict, file)


def json_to_his():
    with open("debug_figs/float32_weights/param_step_50.json", "r") as file:
        data1 = json.load(file)
    with open("debug_figs/bfloat16_weights/param_step_50.json", "r") as file:
        data2 = json.load(file)
    for key1, key2 in zip(sorted(data1.keys()), sorted(data2.keys())):
        plt.hist(
            data1[key1],
            bins=math.ceil(math.sqrt(len(data1[key1]))),
            alpha=0.5,
            label="float32",
        )
        plt.hist(
            data2[key2],
            bins=math.ceil(math.sqrt(len(data1[key2]))),
            alpha=0.5,
            label="bfloat16",
        )
        plt.title(key1)
        plt.legend()
        plt.show()


def grad_hists(model: TransformerModel, step: int):
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        else:
            g_numpy = numpy.random.choice(
                param.grad.flatten().detach().cpu().numpy(), 10**5
            )
            plt.hist(g_numpy, bins=math.ceil(math.sqrt(len(g_numpy))))
            plt.title(name)
            plt.show()
            plt.savefig(f"debug_figs/{name}_{step}.png")
