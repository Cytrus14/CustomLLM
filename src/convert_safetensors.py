import torch
from safetensors.torch import save_file
from src.train import TrainingCheckpoint

checkpoint: TrainingCheckpoint = torch.load("checkpoints/checkpoint_30_000.pth")
state_dict = checkpoint["model_state_dict"]
state_dict_bfloat16 = {k: v.to(torch.bfloat16) for k, v in state_dict.items()}
save_file(state_dict_bfloat16, "checkpoint_30_000.safetensors")
