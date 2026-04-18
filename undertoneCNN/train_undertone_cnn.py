import os
from dataclasses import dataclass

import cv2
import kagglehub
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from pipeline import (
    FaceDetector,
    apply_preprocessing,
    extract_cheeks,
    lab_stats,
)


IMG_SIZE = 128
BATCH_SIZE = 48
EPOCHS = 35
WARMUP_EPOCHS = 4
LEARNING_RATE = 3e-4
MODEL_PATH = "undertone_cnn.pth"
MODEL_NAME = "mobilenet_v3_large"
DEFAULT_PREPROCESSING = "gray_world"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_TO_IDX = {"warm": 0, "cool": 1, "neutral": 2}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


@dataclass
class SampleStats:
    total: int = 0
    kept: int = 0
    skipped_no_face: int = 0
    skipped_no_cheek: int = 0
    skipped_ambiguous: int = 0


def assign_undertone_with_margin(mean_a, mean_b, neutral_band=4.5, strong_margin=8.5):
    delta = mean_b - mean_a
    abs_delta = abs(delta)

    if abs_delta <= neutral_band:
        return "neutral", abs_delta
    if abs_delta < strong_margin:
        return None, abs_delta
    if delta > 0:
        return "warm", abs_delta
    return "cool", abs_delta


def build_dataset(root_dir, detector):
    images = []
    labels = []
    stats = SampleStats()

    for root, _, files in os.walk(root_dir):
        for file_name in files:
            if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            stats.total += 1
            if stats.total % 500 == 0:
                print(f"Processed {stats.total} images | kept {stats.kept}")

            path = os.path.join(root, file_name)
            image = cv2.imread(path)
            if image is None:
                continue

            face = detector.extract_face(image)
            if face is None:
                stats.skipped_no_face += 1
                continue

            roi = extract_cheeks(face)
            if roi is None:
                stats.skipped_no_cheek += 1
                continue

            roi = apply_preprocessing(roi, DEFAULT_PREPROCESSING)
            mean_a, mean_b = lab_stats(roi)
            label, _ = assign_undertone_with_margin(mean_a, mean_b)
            if label is None:
                stats.skipped_ambiguous += 1
                continue

            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_pil = Image.fromarray(roi_rgb).resize((IMG_SIZE, IMG_SIZE))

            images.append(np.array(roi_pil, dtype=np.uint8))
            labels.append(LABEL_TO_IDX[label])
            stats.kept += 1

    print(f"Total scanned: {stats.total}")
    print(f"Collected: {stats.kept}")
    print(f"Skipped (no face): {stats.skipped_no_face}")
    print(f"Skipped (no cheek): {stats.skipped_no_cheek}")
    print(f"Skipped (ambiguous label): {stats.skipped_ambiguous}")

    return images, labels


train_tf = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.88, 1.0)),
        transforms.ColorJitter(brightness=0.18, contrast=0.15, saturation=0.08, hue=0.01),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), value="random"),
    ]
)

eval_tf = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


class UndertoneDataset(Dataset):
    def __init__(self, images, labels, is_train=False):
        self.images = images
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image = train_tf(image) if self.is_train else eval_tf(image)
        return image, label


def load_backbone_weights():
    try:
        return models.MobileNet_V3_Large_Weights.DEFAULT
    except Exception:
        return None


def build_model():
    model = models.mobilenet_v3_large(weights=load_backbone_weights())

    for layer in list(model.features.children())[:-3]:
        for param in layer.parameters():
            param.requires_grad = False

    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(0.25),
        nn.Linear(256, 3),
    )
    return model


def unfreeze_all_features(model):
    for param in model.features.parameters():
        param.requires_grad = True


def run_epoch(model, loader, criterion, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.set_grad_enabled(train_mode):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if train_mode:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if train_mode:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / max(total, 1), correct / max(total, 1), all_preds, all_labels


def main():
    print(f"Using device: {DEVICE}")
    detector = FaceDetector(prototxt_path="deploy.prototxt")

    print("Downloading dataset...")
    dataset_path = kagglehub.dataset_download("jangedoo/utkface-new")
    print(f"Dataset path: {dataset_path}")

    images, labels = build_dataset(dataset_path, detector)

    if len(images) < 100:
        raise RuntimeError("Too few valid samples after preprocessing.")

    x_train, x_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.3, stratify=labels, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    class_ids = np.array(sorted(IDX_TO_LABEL.keys()))
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=np.array(y_train),
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    sample_weights = [class_weights[label] for label in y_train]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_ds = UndertoneDataset(x_train, y_train, is_train=True)
    val_ds = UndertoneDataset(x_val, y_val, is_train=False)
    test_ds = UndertoneDataset(x_test, y_test, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = build_model().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.05)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    best_score = (-1.0, float("inf"))
    patience = 8
    patience_count = 0

    for epoch in range(1, EPOCHS + 1):
        if epoch == WARMUP_EPOCHS + 1:
            unfreeze_all_features(model)
            optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE / 5, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=2, factor=0.5
            )
            print("Unfroze full backbone for fine-tuning")

        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}"
        )

        current_score = (val_acc, -val_loss)
        if current_score > best_score:
            best_score = current_score
            patience_count = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label_to_idx": LABEL_TO_IDX,
                    "idx_to_label": IDX_TO_LABEL,
                    "img_size": IMG_SIZE,
                    "model_name": MODEL_NAME,
                    "classifier_hidden": 256,
                    "default_prep": DEFAULT_PREPROCESSING,
                },
                MODEL_PATH,
            )
            print("Saved best model")
        else:
            patience_count += 1
            if patience_count >= patience:
                print("Early stopping")
                break

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model = build_model().to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc, test_preds, test_labels = run_epoch(model, test_loader, criterion)

    label_names = [IDX_TO_LABEL[i] for i in range(3)]
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}\n")
    print(classification_report(test_labels, test_preds, target_names=label_names))
    print("Confusion Matrix:")
    print(confusion_matrix(test_labels, test_preds))


if __name__ == "__main__":
    main()
