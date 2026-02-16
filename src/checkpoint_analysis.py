import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import torch
from src.train import TrainingCheckpoint

if __name__ == "__main__":
    PLOT_LR = False
    checkpoint_1: TrainingCheckpoint = torch.load(
        "checkpoints_all_kaiming/checkpoint_30_000.pth"
    )
    checkpoint_2: TrainingCheckpoint = torch.load("checkpoints/checkpoint_30_000.pth")

    train_loss_1 = checkpoint_1["train_loss"]
    val_loss_1 = checkpoint_1["val_loss"]
    lr_hist_1 = checkpoint_1["lr_hist"]
    train_loss_2 = checkpoint_2["train_loss"]
    val_loss_2 = checkpoint_2["val_loss"]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(
        tuple(train_loss_1.keys()), tuple(train_loss_1.values()), label="Train Loss 1"
    )
    ax1.plot(
        tuple(val_loss_1.keys()), tuple(val_loss_1.values()), label="Validation Loss 1"
    )
    ax1.plot(
        tuple(train_loss_2.keys()), tuple(train_loss_2.values()), label="Train Loss 2"
    )
    ax1.plot(
        tuple(val_loss_2.keys()), tuple(val_loss_2.values()), label="Validation Loss 2"
    )
    ax1.grid()
    ax1.set_ylabel("Step")
    ax1.set_xlabel("Loss")

    if PLOT_LR:
        ax2 = ax1.twinx()
        ax2.plot(
            tuple(lr_hist_1.keys()),
            tuple(lr_hist_1.values()),
            label="Learning rate",
            color=plt.get_cmap("tab10")(2),
        )
        ax2.yaxis.set_major_formatter(ScalarFormatter())
        ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax2.set_ylabel("Learning Rate")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        plt.title("Loss & Learning Rate")
    else:
        ax1.legend()
        plt.title("Loss")

    plt.show()
