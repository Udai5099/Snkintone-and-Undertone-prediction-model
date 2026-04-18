from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "paper_pipeline_architecture.png"


def add_box(ax, x, y, w, h, color, title, lines):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#1f2937",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#111827")
    ax.text(x + w / 2, y + h * 0.38, "\n".join(lines), ha="center", va="center", fontsize=9.2, color="#111827")


def add_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, linewidth=1.6, color="#374151")
    ax.add_patch(arrow)


def main():
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(12, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    add_box(
        ax,
        0.03,
        0.27,
        0.17,
        0.46,
        "#dbeafe",
        "Dataset Input",
        [
            "Kaggle skin-tone images",
            "Label mapping: light / medium / dark",
            "Invalid samples removed",
        ],
    )
    add_box(
        ax,
        0.25,
        0.27,
        0.17,
        0.46,
        "#dcfce7",
        "Face + ROI",
        [
            "OpenCV face detection",
            "Cheek ROI or full-face ROI",
            "Resize to 160 x 160",
        ],
    )
    add_box(
        ax,
        0.47,
        0.27,
        0.19,
        0.46,
        "#fef3c7",
        "MobileNetV3 Backbone",
        [
            "Conv stem + inverted residual blocks",
            "Depthwise conv + SE attention",
            "Global pooling -> 960-D feature",
        ],
    )
    add_box(
        ax,
        0.71,
        0.27,
        0.12,
        0.46,
        "#fee2e2",
        "Classifier Head",
        [
            "Linear 960 -> 256",
            "Hardswish + Dropout(0.25)",
            "Linear 256 -> 3",
        ],
    )
    add_box(
        ax,
        0.87,
        0.27,
        0.10,
        0.46,
        "#ede9fe",
        "Output",
        [
            "light",
            "medium",
            "dark",
        ],
    )

    add_arrow(ax, 0.20, 0.50, 0.25, 0.50)
    add_arrow(ax, 0.42, 0.50, 0.47, 0.50)
    add_arrow(ax, 0.66, 0.50, 0.71, 0.50)
    add_arrow(ax, 0.83, 0.50, 0.87, 0.50)

    ax.text(0.565, 0.16, "Warm-up head training (5 epochs) -> full fine-tuning", ha="center", fontsize=10, color="#374151")
    ax.text(0.5, 0.90, "Proposed Skin Tone Classification Pipeline", ha="center", fontsize=14, fontweight="bold", color="#111827")

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
