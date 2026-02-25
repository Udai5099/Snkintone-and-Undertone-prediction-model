import os
import cv2
import numpy as np
import kagglehub
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image

# --------------------------------------------------
# Config
# --------------------------------------------------

IMG_SIZE    = 64        # Cheek ROI resized to 64x64
BATCH_SIZE  = 32
EPOCHS      = 30
LR          = 1e-4
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH  = "skintone_mobilenet.pth"

print(f"Using device: {DEVICE}")

# --------------------------------------------------
# Download Datasets
# --------------------------------------------------

print("\nDownloading datasets...")
path1 = kagglehub.dataset_download("ducnguyen168/dataset-skin-tone")
path2 = kagglehub.dataset_download("adityakammati/skintone-dataset")
print("Datasets ready ✅")

# --------------------------------------------------
# Load DNN Face Detector
# --------------------------------------------------

net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# --------------------------------------------------
# Face Detection
# FIX: Threshold 0.3 to avoid missing dark-skinned faces
# --------------------------------------------------

def extract_face(image):

    orig_h, orig_w = image.shape[:2]
    small = cv2.resize(image, (300, 300))
    h, w  = small.shape[:2]

    blob = cv2.dnn.blobFromImage(small, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > 0.3:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")
            x1 = max(0, int(x1 * orig_w / 300))
            y1 = max(0, int(y1 * orig_h / 300))
            x2 = min(orig_w, int(x2 * orig_w / 300))
            y2 = min(orig_h, int(y2 * orig_h / 300))
            face = image[y1:y2, x1:x2]
            if face.size == 0:
                return None
            return face

    return None

# --------------------------------------------------
# Cheek ROI Extraction
# No aggressive CLAHE — CNN learns its own color features
# --------------------------------------------------

def extract_cheeks(face):

    h, w, _ = face.shape

    left  = face[int(h * 0.45):int(h * 0.7), int(w * 0.15):int(w * 0.4)]
    right = face[int(h * 0.45):int(h * 0.7), int(w * 0.6):int(w * 0.85)]

    if left.size == 0 or right.size == 0:
        return None

    try:
        roi = np.concatenate([left, right], axis=1)
    except Exception:
        return None

    if roi.shape[0] < 10 or roi.shape[1] < 10:
        return None

    return roi

# --------------------------------------------------
# Label Normalization
# --------------------------------------------------

LABEL_MAP = {"light": 0, "medium": 1, "dark": 2}
IDX_MAP   = {v: k for k, v in LABEL_MAP.items()}

def normalize_label(label):
    label = label.lower()
    if label in ["light", "fair"]:
        return "light"
    elif label in ["mid-light", "mid-dark", "medium"]:
        return "medium"
    elif label == "dark":
        return "dark"
    return None

# --------------------------------------------------
# Dataset Builder — returns raw numpy ROI images + labels
# --------------------------------------------------

def build_dataset(root):

    images, labels = [], []
    counter = 0
    skipped_no_face  = 0
    skipped_no_cheek = 0
    skipped_no_label = 0

    for root_dir, dirs, files in os.walk(root):
        for file in files:
            if not file.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            counter += 1
            if counter % 50 == 0:
                print(f"  Processed {counter} images  (collected {len(images)})...")

            label_str = normalize_label(os.path.basename(root_dir))
            if label_str is None:
                skipped_no_label += 1
                continue

            img_path = os.path.join(root_dir, file)
            image    = cv2.imread(img_path)
            if image is None:
                continue

            face = extract_face(image)
            if face is None:
                skipped_no_face += 1
                continue

            roi = extract_cheeks(face)
            if roi is None:
                skipped_no_cheek += 1
                continue

            # Convert BGR → RGB and resize
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_pil = Image.fromarray(roi_rgb).resize((IMG_SIZE, IMG_SIZE))

            images.append(np.array(roi_pil))
            labels.append(LABEL_MAP[label_str])

    print(f"\n  Samples collected: {len(images)}")
    print(f"  Skipped no label:  {skipped_no_label}")
    print(f"  Skipped no face:   {skipped_no_face}")
    print(f"  Skipped no cheek:  {skipped_no_cheek}")

    return images, labels

# --------------------------------------------------
# Transforms
# Base: used for validation/test
# Dark augment: applied only to dark class during training
# --------------------------------------------------

base_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

dark_augment = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

train_augment = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --------------------------------------------------
# PyTorch Dataset
# Applies dark_augment to dark samples, train_augment to others
# --------------------------------------------------

class SkinToneDataset(Dataset):

    def __init__(self, images, labels, is_train=False):
        self.images   = images
        self.labels   = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img   = self.images[idx]   # numpy uint8 HxWxC RGB
        label = self.labels[idx]

        if self.is_train:
            # Apply stronger augmentation on dark class
            if label == LABEL_MAP["dark"]:
                img = dark_augment(img)
            else:
                img = train_augment(img)
        else:
            img = base_transform(img)

        return img, label

# --------------------------------------------------
# Build Both Datasets
# --------------------------------------------------

print("\n--- Building Dataset 1 ---")
images1, labels1 = build_dataset(path1)

print("\n--- Building Dataset 2 ---")
images2, labels2 = build_dataset(path2)

all_images = images1 + images2
all_labels = labels1 + labels2

print(f"\nTotal samples: {len(all_images)}")
for name, idx in LABEL_MAP.items():
    print(f"  {name}: {sum(l == idx for l in all_labels)}")

# --------------------------------------------------
# Train / Val / Test Split (stratified)
# 70% train | 15% val | 15% test
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    all_images, all_labels,
    test_size=0.3,
    stratify=all_labels,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# --------------------------------------------------
# Strategy 1: Class Weights in Loss Function
# --------------------------------------------------

class_weights = compute_class_weight(
    "balanced",
    classes=np.array([0, 1, 2]),
    y=np.array(y_train)
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
print(f"\nClass weights: {dict(zip(LABEL_MAP.keys(), class_weights.round(3)))}")

# --------------------------------------------------
# Strategy 2: WeightedRandomSampler
# Ensures every batch has balanced class representation
# --------------------------------------------------

sample_weights = [class_weights[label] for label in y_train]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_dataset = SkinToneDataset(X_train, y_train, is_train=True)
val_dataset   = SkinToneDataset(X_val,   y_val,   is_train=False)
test_dataset  = SkinToneDataset(X_test,  y_test,  is_train=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

# --------------------------------------------------
# MobileNetV3-Small Model
# Pretrained on ImageNet, final layer replaced for 3 classes
# --------------------------------------------------

def build_model():
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    # Freeze early layers — only fine-tune last 2 blocks + classifier
    layers = list(model.features.children())
    for layer in layers[:-2]:
        for param in layer.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(256, 3)   # 3 classes: light / medium / dark
    )

    return model

model = build_model().to(DEVICE)

# --------------------------------------------------
# Loss, Optimizer, Scheduler
# --------------------------------------------------

# Strategy 1: weighted loss
criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=1e-4
)

# Reduce LR when val loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", patience=3, factor=0.5
)

# --------------------------------------------------
# Training Loop
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for imgs, lbls in loader:
        imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == lbls).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            outputs    = model(imgs)
            loss       = criterion(outputs, lbls)

            total_loss += loss.item() * imgs.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == lbls).sum().item()
            total      += imgs.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


print("\n========== Training ==========\n")

best_val_loss = float("inf")
patience_counter = 0
EARLY_STOP_PATIENCE = 7

for epoch in range(1, EPOCHS + 1):

    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)

    scheduler.step(val_loss)

    print(f"Epoch {epoch:02d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.3f} | "
          f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f}")

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "label_map":   LABEL_MAP,
            "idx_map":     IDX_MAP,
            "img_size":    IMG_SIZE,
        }, MODEL_PATH)
        print(f"  ✅ Best model saved (val_loss={val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
            break

# --------------------------------------------------
# Final Evaluation on Test Set
# --------------------------------------------------

print("\n========== Test Set Evaluation ==========\n")

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state"])

_, test_acc, test_preds, test_labels = evaluate(model, test_loader, criterion)

label_names = [IDX_MAP[i] for i in range(3)]

print(f"Test Accuracy: {test_acc:.4f}\n")
print(classification_report(test_labels, test_preds, target_names=label_names))

print("Confusion Matrix (rows=actual, cols=predicted):")
print(f"Classes: {label_names}")
print(confusion_matrix(test_labels, test_preds))