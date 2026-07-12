from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_histories(files: list[str], labels: list[str], output_path: str) -> None:
    if len(files) != len(labels):
        raise ValueError("Number of files and labels must match.")

    plt.style.use("seaborn-v0_8-muted")
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(15, 6))

    for file_path, label in zip(files, labels):
        with open(file_path, "r", encoding="utf-8") as handle:
            history = json.load(handle)

        epochs = [entry["epoch"] for entry in history]
        train_loss = [entry["train_loss"] for entry in history]
        test_acc = [entry["test_acc"] for entry in history]

        loss_ax.plot(epochs, train_loss, marker="o", label=f"{label} (Loss)")
        acc_ax.plot(epochs, test_acc, marker="s", label=f"{label} (Acc)")

    loss_ax.set_title("Training Loss Comparison", fontsize=14, fontweight="bold")
    loss_ax.set_xlabel("Epoch", fontsize=12)
    loss_ax.set_ylabel("Loss", fontsize=12)
    loss_ax.grid(True, linestyle="--", alpha=0.7)
    loss_ax.legend()

    acc_ax.set_title("Testing Accuracy Comparison", fontsize=14, fontweight="bold")
    acc_ax.set_xlabel("Epoch", fontsize=12)
    acc_ax.set_ylabel("Accuracy (%)", fontsize=12)
    acc_ax.grid(True, linestyle="--", alpha=0.7)
    acc_ax.legend(loc="lower right")

    plt.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300)
    print(f"Plot saved to {output_path}")
