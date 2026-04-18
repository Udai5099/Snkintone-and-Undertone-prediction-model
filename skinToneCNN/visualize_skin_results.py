import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

epochs = list(range(1, 28))

train_loss = [
    0.5227, 0.4201, 0.3908, 0.3685, 0.3569, 0.3281, 0.3161, 0.2990, 0.2876,
    0.2786, 0.2744, 0.2679, 0.2614, 0.2537, 0.2527, 0.2482, 0.2487, 0.2494,
    0.2495, 0.2442, 0.2415, 0.2454, 0.2453, 0.2438, 0.2439, 0.2430, 0.2386
]

val_loss = [
    0.5062, 0.4584, 0.4426, 0.4167, 0.3998, 0.3870, 0.3754, 0.3787, 0.3812,
    0.3918, 0.3871, 0.3911, 0.4026, 0.3942, 0.3923, 0.3951, 0.3937, 0.3936,
    0.3973, 0.3949, 0.3945, 0.3965, 0.3956, 0.3966, 0.3978, 0.3978, 0.3980
]

train_acc = [
    0.772, 0.841, 0.860, 0.873, 0.881, 0.898, 0.905, 0.917, 0.925,
    0.932, 0.933, 0.939, 0.943, 0.948, 0.949, 0.951, 0.953, 0.951,
    0.953, 0.956, 0.958, 0.956, 0.956, 0.956, 0.956, 0.956, 0.957
]

val_acc = [
    0.7864, 0.8248, 0.8355, 0.8550, 0.8648, 0.8772, 0.8845, 0.8849, 0.8800,
    0.8857, 0.8941, 0.8900, 0.8930, 0.8940, 0.8920, 0.8920, 0.8945, 0.8930,
    0.8961, 0.8940, 0.8950, 0.8940, 0.8950, 0.8930, 0.8940, 0.8950, 0.8950
]

cm = np.array([
    [1372, 292,   1],
    [ 284, 2299,  2],
    [   0,   0, 1378]
])

labels = ["light", "medium", "dark"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs, train_loss, label="Train Loss", linewidth=2)
axes[0].plot(epochs, val_loss, label="Val Loss", linewidth=2)
axes[0].axvline(6, color="gray", linestyle="--", alpha=0.7, label="Full fine-tuning")
axes[0].set_title("Loss by Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs, train_acc, label="Train Acc", linewidth=2)
axes[1].plot(epochs, val_acc, label="Val Acc", linewidth=2)
axes[1].axhline(0.90, color="red", linestyle="--", alpha=0.7, label="90% target")
axes[1].axvline(6, color="gray", linestyle="--", alpha=0.7, label="Full fine-tuning")
axes[1].set_title("Accuracy by Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
