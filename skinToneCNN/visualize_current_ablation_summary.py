import json
from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT_DIR = Path("ablation_results")
SUMMARY_PATH = OUTPUT_DIR / "current_ablation_summary.json"

CURRENT_RESULTS = [
    {
        "experiment": "Baseline Large + Cheeks + Full FT",
        "metric_type": "Best Validation",
        "accuracy": 0.8957,
        "loss": 0.3884,
    },
    {
        "experiment": "Large + Full Face + Full FT",
        "metric_type": "Best Validation",
        "accuracy": 0.9000,
        "loss": 0.3874,
    },
    {
        "experiment": "Small + Cheeks + Full FT",
        "metric_type": "Final Test",
        "accuracy": 0.8836,
        "loss": 0.3762,
    },
    {
        "experiment": "Large + Cheeks + Frozen",
        "metric_type": "Best Validation",
        "accuracy": 0.8925,
        "loss": 0.3926,
    },
]


def save_summary_json():
    OUTPUT_DIR.mkdir(exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(CURRENT_RESULTS, handle, indent=2)
    print(f"Saved {SUMMARY_PATH}")


def plot_accuracy_bar():
    experiments = [row["experiment"] for row in CURRENT_RESULTS]
    accuracies = [row["accuracy"] * 100 for row in CURRENT_RESULTS]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]

    plt.figure(figsize=(11, 6))
    bars = plt.bar(experiments, accuracies, color=colors)
    plt.axhline(90.0, color="red", linestyle="--", linewidth=1.8, label="90% target")

    for bar, row in zip(bars, CURRENT_RESULTS):
        value = row["accuracy"] * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.15,
            f"{value:.2f}%\n({row['metric_type']})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.title("Ablation Study Comparison")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    out_path = OUTPUT_DIR / "current_ablation_accuracy_bar.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_accuracy_loss_scatter():
    plt.figure(figsize=(8, 6))
    for row in CURRENT_RESULTS:
        x = row["loss"]
        y = row["accuracy"] * 100
        marker = "o" if row["metric_type"] == "Final Test" else "s"
        plt.scatter(x, y, s=110, marker=marker, label=row["experiment"])
        plt.text(x + 0.0008, y + 0.03, row["experiment"], fontsize=8)

    plt.title("Ablation Study: Accuracy vs Loss")
    plt.xlabel("Loss")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = OUTPUT_DIR / "current_ablation_accuracy_loss.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    save_summary_json()
    plot_accuracy_bar()
    plot_accuracy_loss_scatter()
