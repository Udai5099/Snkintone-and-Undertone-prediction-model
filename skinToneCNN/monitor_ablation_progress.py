import os
import re
import time
from pathlib import Path


LOG_DIR = Path("ablation_results")
TARGETS = {
    "baseline_large_cheeks_fullft": "Baseline Large + Cheeks + Full FT",
    "ablation_large_face_fullft": "Large + Full Face + Full FT",
    "ablation_small_cheeks_fullft": "Small + Cheeks + Full FT",
    "ablation_large_cheeks_frozen": "Large + Cheeks + Frozen",
}
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+\|\s+Train Loss:\s+([0-9.]+)\s+Acc:\s+([0-9.]+)\s+\|\s+Val Loss:\s+([0-9.]+)\s+Acc:\s+([0-9.]+)"
)


def latest_epoch(log_path: Path):
    if not log_path.exists():
        return None
    latest = None
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = EPOCH_RE.search(line)
            if match:
                latest = {
                    "epoch": int(match.group(1)),
                    "total_epochs": int(match.group(2)),
                    "train_loss": float(match.group(3)),
                    "train_acc": float(match.group(4)),
                    "val_loss": float(match.group(5)),
                    "val_acc": float(match.group(6)),
                }
    return latest


def print_snapshot():
    print("=" * 88)
    print(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 88)
    for stem, label in TARGETS.items():
        log_path = LOG_DIR / f"{stem}.out.log"
        epoch = latest_epoch(log_path)
        if epoch is None:
            status = "No epoch output yet"
        else:
            status = (
                f"Epoch {epoch['epoch']:02d}/{epoch['total_epochs']} | "
                f"Train {epoch['train_loss']:.4f}/{epoch['train_acc']:.3f} | "
                f"Val {epoch['val_loss']:.4f}/{epoch['val_acc']:.3f}"
            )
        print(f"{label:<34} {status}")


if __name__ == "__main__":
    print_snapshot()
