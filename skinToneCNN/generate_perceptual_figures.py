import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ablation_results"
HISTORY_PATH = RESULTS_DIR / "ablation_large_face_fullft_history.json"
RESULTS_PATH = RESULTS_DIR / "ablation_large_face_fullft_results.json"
LOSS_CURVES_OUT = RESULTS_DIR / "perceptual_loss_curves.png"
ACC_CURVES_OUT = RESULTS_DIR / "perceptual_accuracy_curves.png"
CM_OUT = RESULTS_DIR / "perceptual_confusion_matrix.png"


def main():
    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100 for row in history]
    val_acc = [row["val_acc"] * 100 for row in history]

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.plot(epochs, train_loss, color="#1f77b4", linewidth=2.3, label="Train Loss")
    ax.plot(epochs, val_loss, color="#d62728", linewidth=2.3, label="Validation Loss")
    ax.set_title("Perceptual-Loss Model: Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(LOSS_CURVES_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.plot(epochs, train_acc, color="#2ca02c", linewidth=2.3, label="Train Accuracy")
    ax.plot(epochs, val_acc, color="#9467bd", linewidth=2.3, label="Validation Accuracy")
    ax.axhline(results["test_accuracy"] * 100, color="black", linestyle="--", linewidth=1.4, label="Test Accuracy")
    ax.set_title("Perceptual-Loss Model: Training and Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ACC_CURVES_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)

    matrix = np.array(results["confusion_matrix"], dtype=int)
    labels = ["light", "medium", "dark"]

    fig, ax = plt.subplots(figsize=(6.1, 5.2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Perceptual-Loss Model Confusion Matrix")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.55 else "black"
            ax.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Count", rotation=90, va="bottom")
    fig.tight_layout()
    fig.savefig(CM_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
