from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "perceptual_system_design.png"


def add_box(ax, x, y, w, h, title, lines, facecolor):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#1f2937",
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111827")
    ax.text(x + w / 2, y + h * 0.36, "\n".join(lines), ha="center", va="center", fontsize=8.6, color="#111827")


def add_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15, linewidth=1.5, color="#374151")
    ax.add_patch(arrow)


def main():
    plt.style.use("seaborn-v0_8-white")
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    add_box(
        ax,
        0.03,
        0.28,
        0.15,
        0.42,
        "Input Images",
        [
            "35,447 in-the-wild images",
            "Light / Medium / Dark",
            "Stratified split",
        ],
        "#dbeafe",
    )
    add_box(
        ax,
        0.22,
        0.28,
        0.16,
        0.42,
        "Preprocessing",
        [
            "Resize to 160 x 160",
            "Augmentation + normalization",
            "Batch sampling",
        ],
        "#dcfce7",
    )
    add_box(
        ax,
        0.42,
        0.28,
        0.18,
        0.42,
        "MobileNetV3-Large",
        [
            "Conv stem + bottlenecks",
            "Depthwise conv + SE blocks",
            "Global pooling -> 960-D",
        ],
        "#fef3c7",
    )
    add_box(
        ax,
        0.64,
        0.28,
        0.12,
        0.42,
        "Classifier",
        [
            "Linear 960 -> 256",
            "Hardswish + Dropout",
            "Linear 256 -> 3",
        ],
        "#fee2e2",
    )
    add_box(
        ax,
        0.80,
        0.28,
        0.17,
        0.42,
        "SkinTone-Perceptual Loss",
        [
            "WCE-LS term",
            "+ perceptual margin term",
            "CIELAB distance matrix",
        ],
        "#ede9fe",
    )

    add_arrow(ax, 0.18, 0.49, 0.22, 0.49)
    add_arrow(ax, 0.38, 0.49, 0.42, 0.49)
    add_arrow(ax, 0.60, 0.49, 0.64, 0.49)
    add_arrow(ax, 0.76, 0.49, 0.80, 0.49)

    ax.text(0.5, 0.88, "System Design of the Proposed SkinTone-Perceptual Framework", ha="center", fontsize=14, fontweight="bold", color="#111827")
    ax.text(0.5, 0.14, "Warm-up head training (epochs 1-5) followed by full fine-tuning from epoch 6 onward", ha="center", fontsize=9.7, color="#374151")

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
