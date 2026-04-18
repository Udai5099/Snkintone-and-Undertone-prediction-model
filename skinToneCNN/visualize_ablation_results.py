import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULT_DIR = Path("ablation_results")
TARGETS = {
    "baseline_large_cheeks_fullft": "Baseline Large + Cheeks + Full FT",
    "ablation_large_face_fullft": "Large + Full Face + Full FT",
    "ablation_small_cheeks_fullft": "Small + Cheeks + Full FT",
    "ablation_large_cheeks_frozen": "Large + Cheeks + Frozen",
}
SHORT_LABELS = {
    "baseline_large_cheeks_fullft": "Large + Cheeks\nFull FT",
    "ablation_large_face_fullft": "Large + Full Face\nFull FT",
    "ablation_small_cheeks_fullft": "Small + Cheeks\nFull FT",
    "ablation_large_cheeks_frozen": "Large + Cheeks\nFrozen",
}
CLASS_NAMES = ["light", "medium", "dark"]
COLORS = {
    "baseline_large_cheeks_fullft": "#2563eb",
    "ablation_large_face_fullft": "#059669",
    "ablation_small_cheeks_fullft": "#d97706",
    "ablation_large_cheeks_frozen": "#dc2626",
}


def apply_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
        }
    )


def load_history(stem):
    path = RESULT_DIR / f"{stem}_history.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_results(stem):
    path = RESULT_DIR / f"{stem}_results.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_metric(metric_key, title, output_name):
    apply_style()
    plt.figure(figsize=(10, 6))
    plotted = False
    for stem, label in TARGETS.items():
        history = load_history(stem)
        if not history:
            continue
        epochs = [row["epoch"] for row in history]
        values = [row[metric_key] for row in history]
        plt.plot(epochs, values, linewidth=2.4, label=label, color=COLORS[stem])
        plotted = True

    if not plotted:
        print(f"No history files found for {metric_key}.")
        return

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric_key.replace("_", " ").title())
    plt.grid(True, alpha=0.22)
    plt.legend(frameon=True)
    plt.tight_layout()
    out_path = RESULT_DIR / output_name
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def build_summary_rows():
    rows = []
    for stem, label in TARGETS.items():
        payload = load_results(stem)
        if not payload:
            continue
        rows.append(
            {
                "stem": stem,
                "experiment": label,
                "test_accuracy": payload["test_accuracy"],
                "test_loss": payload["test_loss"],
                "best_val_acc": payload["best_val_acc"],
                "best_val_loss": payload["best_val_loss"],
                "runtime_seconds": payload["total_runtime_seconds"],
                "confusion_matrix": payload["confusion_matrix"],
            }
        )
    return rows


def write_summary_table(rows):
    if not rows:
        print("No result files found yet.")
        return

    summary_path = RESULT_DIR / "ablation_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    print(f"Saved {summary_path}")


def plot_test_summary(rows):
    if not rows:
        return

    apply_style()
    labels = [SHORT_LABELS[row["stem"]] for row in rows]
    accuracies = [row["test_accuracy"] * 100 for row in rows]
    losses = [row["test_loss"] for row in rows]
    x = np.arange(len(rows))
    colors = [COLORS[row["stem"]] for row in rows]
    best_idx = int(np.argmax(accuracies))

    plt.figure(figsize=(10, 6))
    bars = plt.bar(x, accuracies, color=colors, edgecolor="#1f2937", linewidth=0.8)
    plt.xticks(x, labels)
    plt.ylabel("Test Accuracy (%)")
    plt.title("Final Test Accuracy by Model")
    plt.ylim(min(accuracies) - 2, max(accuracies) + 1.5)
    plt.grid(axis="y", alpha=0.18)
    for idx, (bar, value) in enumerate(zip(bars, accuracies)):
        weight = "bold" if idx == best_idx else "normal"
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.08, f"{value:.2f}", ha="center", fontweight=weight)
    plt.annotate(
        "Best",
        xy=(x[best_idx], accuracies[best_idx]),
        xytext=(0, 18),
        textcoords="offset points",
        ha="center",
        color="#065f46",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#065f46", "lw": 1.2},
    )
    plt.tight_layout()
    out_path = RESULT_DIR / "ablation_test_accuracy_bar.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")

    fig, ax1 = plt.subplots(figsize=(10, 6))
    width = 0.22
    offset = 0.18
    ax1.bar(x - offset, accuracies, color=colors, width=width, label="Test Accuracy (%)", edgecolor="#1f2937", linewidth=0.8)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(min(accuracies) - 2, max(accuracies) + 1.5)
    ax1.grid(axis="y", alpha=0.18)

    ax2 = ax1.twinx()
    ax2.bar(x + offset, losses, color="#111827", width=width, alpha=0.85, label="Test Loss")
    ax2.set_ylabel("Test Loss")
    ax2.set_ylim(0, max(losses) * 1.35)

    ax1.set_title("Final Test Accuracy and Loss by Model")
    lines, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels1 + labels2, loc="upper right")
    plt.tight_layout()
    out_path = RESULT_DIR / "ablation_test_accuracy_loss.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_confusion_matrix(matrix, title, output_name):
    apply_style()
    matrix = np.array(matrix)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    row_sums = matrix.sum(axis=1, keepdims=True).clip(min=1)
    matrix_pct = matrix / row_sums * 100.0
    threshold = matrix.max() / 2
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "black"
            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n{matrix_pct[i, j]:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    out_path = RESULT_DIR / output_name
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_all_confusion_matrices(rows):
    apply_style()
    for row in rows:
        stem = row["stem"]
        title = f"Confusion Matrix: {row['experiment']}"
        output_name = f"{stem}_confusion_matrix.png"
        plot_confusion_matrix(row["confusion_matrix"], title, output_name)

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 10.2), constrained_layout=True)
    axes = axes.flatten()
    for ax, row in zip(axes, rows):
        matrix = np.array(row["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        ax.set_title(row["experiment"], fontsize=10.5, fontweight="bold")
        ax.set_xticks(np.arange(len(CLASS_NAMES)))
        ax.set_yticks(np.arange(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, fontsize=9)
        ax.set_yticklabels(CLASS_NAMES, fontsize=9)
        row_sums = matrix.sum(axis=1, keepdims=True).clip(min=1)
        matrix_pct = matrix / row_sums * 100.0
        threshold = matrix.max() / 2
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] > threshold else "black"
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]}\n{matrix_pct[i, j]:.1f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    out_path = RESULT_DIR / "ablation_confusion_matrices_grid.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_training_curves_grid():
    apply_style()
    metric_specs = [
        ("train_loss", "Train Loss"),
        ("val_loss", "Validation Loss"),
        ("train_acc", "Train Accuracy"),
        ("val_acc", "Validation Accuracy"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax, (metric_key, title) in zip(axes, metric_specs):
        plotted = False
        for stem, label in TARGETS.items():
            history = load_history(stem)
            if not history:
                continue
            epochs = [row["epoch"] for row in history]
            values = [row[metric_key] for row in history]
            if "acc" in metric_key:
                values = [value * 100 for value in values]
            ax.plot(epochs, values, linewidth=2.3, label=label, color=COLORS[stem])
            plotted = True
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Percent" if "Accuracy" in title else title)
        ax.grid(True, alpha=0.22)
        if plotted:
            ax.legend(fontsize=8, frameon=True)

    plt.tight_layout()
    out_path = RESULT_DIR / "ablation_training_curves_grid.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_metric("train_loss", "Ablation Study: Train Loss", "ablation_train_loss.png")
    plot_metric("val_loss", "Ablation Study: Validation Loss", "ablation_val_loss.png")
    plot_metric("train_acc", "Ablation Study: Train Accuracy", "ablation_train_acc.png")
    plot_metric("val_acc", "Ablation Study: Validation Accuracy", "ablation_val_acc.png")

    rows = build_summary_rows()
    write_summary_table(rows)
    plot_test_summary(rows)
    plot_training_curves_grid()
    plot_all_confusion_matrices(rows)
