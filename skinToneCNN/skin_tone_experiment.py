import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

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


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_MAP = {"light": 0, "medium": 1, "dark": 2}
IDX_MAP = {v: k for k, v in LABEL_MAP.items()}
BASE_DIR = Path(__file__).resolve().parent
DATASET_NAMES = (
    "ducnguyen168/dataset-skin-tone",
    "adityakammati/skintone-dataset"
)
ab=(
    "usamarana/skin-tone-classification-dataset",
    )
@dataclass
class ExperimentConfig:
    experiment_name: str
    model_name: str = "mobilenet_v3_large"
    loss_name: str = "focal_cross_entropy"
    dataset_names: tuple[str, ...] = DATASET_NAMES
    img_size: int = 160
    batch_size: int = 48
    epochs: int = 40
    warmup_epochs: int = 5
    learning_rate: float = 3e-4
    classifier_hidden: int = 256
    dropout: float = 0.25
    label_smoothing: float = 0.05
    focal_gamma: float = 2.0
    ordinal_margin_base: float = 0.2
    ordinal_alpha: float = 1.0
    ordinal_beta: float = 0.3
    perceptual_margin_base: float = 0.2
    perceptual_alpha: float = 1.0
    perceptual_beta: float = 0.3
    use_class_weights: bool = True
    use_weighted_sampler: bool = True
    ldam_scale: float = 30.0
    ldam_max_margin: float = 0.5
    use_cheek_roi: bool = True
    full_fine_tuning: bool = True
    model_path: str = ""
    history_path: str = ""
    results_path: str = ""

    def materialize_paths(self):
        output_dir = "ablation_results"
        os.makedirs(output_dir, exist_ok=True)
        if not self.model_path:
            self.model_path = os.path.join(output_dir, f"{self.experiment_name}.pth")
        if not self.history_path:
            self.history_path = os.path.join(output_dir, f"{self.experiment_name}_history.json")
        if not self.results_path:
            self.results_path = os.path.join(output_dir, f"{self.experiment_name}_results.json")


@dataclass
class BuildStats:
    total: int = 0
    kept: int = 0
    skipped_no_face: int = 0
    skipped_no_roi: int = 0
    skipped_no_label: int = 0
    fallback_full_face: int = 0
    fallback_full_image: int = 0


class FaceDetector:
    def __init__(
        self,
        prototxt_path="deploy.prototxt",
        model_path="res10_300x300_ssd_iter_140000.caffemodel",
        conf_threshold=0.3,
    ):
        self.conf_threshold = conf_threshold
        prototxt_path = self._resolve_asset_path(prototxt_path)
        model_path = self._resolve_asset_path(model_path)
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.net = None
        if prototxt_path.exists() and model_path.exists():
            self.net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(model_path))

    @staticmethod
    def _resolve_asset_path(path_str):
        candidate = Path(path_str)
        if candidate.is_absolute():
            return candidate
        direct = Path.cwd() / candidate
        if direct.exists():
            return direct
        return BASE_DIR / candidate

    def extract_face(self, image):
        if image is None:
            return None
        if self.net is not None:
            face = self._extract_face_dnn(image)
            if face is not None:
                return face
        return self._extract_face_haar(image)

    def _extract_face_dnn(self, image):
        h0, w0 = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )
        self.net.setInput(blob)
        detections = self.net.forward()[0, 0]
        if detections.shape[0] == 0:
            return None

        best_idx = int(np.argmax(detections[:, 2]))
        conf = float(detections[best_idx, 2])
        if conf < self.conf_threshold:
            return None

        x1, y1, x2, y2 = detections[best_idx, 3:7]
        x1 = max(0, int(x1 * w0))
        y1 = max(0, int(y1 * h0))
        x2 = min(w0, int(x2 * w0))
        y2 = min(h0, int(y2 * h0))
        if x2 <= x1 or y2 <= y1:
            return None

        face = image[y1:y2, x1:x2]
        return face if face.size > 0 else None

    def _extract_face_haar(self, image):
        resized = cv2.resize(image, (500, 500))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.haar.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=3,
            minSize=(30, 30),
        )
        if len(faces) == 0:
            return None

        x, y, w, h = faces[0]
        face = resized[y : y + h, x : x + w]
        return face if face.size > 0 else None


def extract_cheeks(face):
    h, w = face.shape[:2]
    left = face[int(h * 0.45) : int(h * 0.70), int(w * 0.15) : int(w * 0.40)]
    right = face[int(h * 0.45) : int(h * 0.70), int(w * 0.60) : int(w * 0.85)]
    if left.size == 0 or right.size == 0:
        return None

    roi = np.concatenate([left, right], axis=1)
    if roi.shape[0] < 10 or roi.shape[1] < 10:
        return None
    return roi


def extract_face_roi(face):
    if face is None or face.size == 0:
        return None
    return face


def normalize_label(label):
    label = label.lower().replace("_", "-").strip()
    if label in {"light", "fair", "very-light", "white"}:
        return "light"
    if label in {"medium", "mid-light", "mid-dark", "tan", "brown"}:
        return "medium"
    if label in {"dark", "deep", "black"}:
        return "dark"
    return None


def make_transforms(img_size):
    train_transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.12, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), value="random"),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


class SkinToneDataset(Dataset):
    def __init__(self, images, labels, train_transform, eval_transform, is_train=False):
        self.images = images
        self.labels = labels
        self.train_transform = train_transform
        self.eval_transform = eval_transform
        self.is_train = is_train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        transform = self.train_transform if self.is_train else self.eval_transform
        return transform(image), label


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
            reduction="none",
        )

    def forward(self, logits, targets):
        ce_loss = self.cross_entropy(logits, targets)
        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce_loss).mean()


class LDAMLoss(nn.Module):
    def __init__(
        self,
        class_counts,
        weight=None,
        max_margin=0.5,
        scale=30.0,
        label_smoothing=0.0,
    ):
        super().__init__()
        class_counts = np.asarray(class_counts, dtype=np.float32)
        margins = 1.0 / np.sqrt(np.sqrt(np.clip(class_counts, a_min=1.0, a_max=None)))
        margins = margins * (max_margin / margins.max())
        self.register_buffer("margins", torch.tensor(margins, dtype=torch.float32))
        self.weight = weight
        self.scale = scale
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        adjusted_logits = logits.clone()
        batch_margins = self.margins[targets]
        adjusted_logits[torch.arange(logits.size(0), device=logits.device), targets] -= batch_margins
        return nn.functional.cross_entropy(
            self.scale * adjusted_logits,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )


class SkinToneOrdinalLoss(nn.Module):
    def __init__(
        self,
        weight=None,
        label_smoothing=0.0,
        margin_base=0.2,
        alpha=1.0,
        beta=0.3,
    ):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
        )
        self.margin_base = margin_base
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits, targets):
        ce_loss = self.cross_entropy(logits, targets)

        true_logits = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        masked_logits = logits.masked_fill(
            torch.nn.functional.one_hot(targets, num_classes=logits.size(1)).bool(),
            float("-inf"),
        )
        max_other_logits, max_other_indices = masked_logits.max(dim=1)
        class_distance = (targets - max_other_indices).abs().float()
        num_classes = logits.size(1)
        scaled_margin = self.margin_base * class_distance / max(num_classes - 1, 1)
        margin_gap = true_logits - max_other_logits
        margin_loss = torch.relu(scaled_margin - margin_gap).mean()

        return self.alpha * ce_loss + self.beta * margin_loss


class SkinTonePerceptualLoss(nn.Module):
    def __init__(
        self,
        weight=None,
        label_smoothing=0.0,
        margin_base=0.2,
        alpha=1.0,
        beta=0.3,
        perceptual_matrix=None,
    ):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss(
            weight=weight,
            label_smoothing=label_smoothing,
        )
        self.margin_base = margin_base
        self.alpha = alpha
        self.beta = beta
        if perceptual_matrix is None:
            perceptual_matrix = torch.eye(len(IDX_MAP), dtype=torch.float32)
        self.register_buffer("perceptual_matrix", perceptual_matrix.float())

    def forward(self, logits, targets):
        ce_loss = self.cross_entropy(logits, targets)

        true_logits = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
        masked_logits = logits.masked_fill(
            torch.nn.functional.one_hot(targets, num_classes=logits.size(1)).bool(),
            float("-inf"),
        )
        max_other_logits, max_other_indices = masked_logits.max(dim=1)
        scaled_margin = self.margin_base * self.perceptual_matrix[targets, max_other_indices]
        margin_gap = true_logits - max_other_logits
        margin_loss = torch.relu(scaled_margin - margin_gap).mean()

        return self.alpha * ce_loss + self.beta * margin_loss


def load_backbone_weights(model_name):
    try:
        if model_name == "mobilenet_v3_small":
            return models.MobileNet_V3_Small_Weights.DEFAULT
        if model_name == "resnet50":
            return models.ResNet50_Weights.DEFAULT
        if model_name == "efficientnet_b0":
            return models.EfficientNet_B0_Weights.DEFAULT
        return models.MobileNet_V3_Large_Weights.DEFAULT
    except Exception:
        return None


def build_model(config):
    if config.model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=load_backbone_weights(config.model_name))
        for layer in list(model.features.children())[:-3]:
            for param in layer.parameters():
                param.requires_grad = False

        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, config.classifier_hidden),
            nn.Hardswish(),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.classifier_hidden, 3),
        )
        return model

    if config.model_name == "resnet50":
        model = models.resnet50(weights=load_backbone_weights(config.model_name))
        for module in [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]:
            for param in module.parameters():
                param.requires_grad = False

        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, config.classifier_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.classifier_hidden, 3),
        )
        return model

    if config.model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=load_backbone_weights(config.model_name))
        for layer in list(model.features.children())[:-2]:
            for param in layer.parameters():
                param.requires_grad = False

        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=config.dropout, inplace=True),
            nn.Linear(in_features, config.classifier_hidden),
            nn.SiLU(),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.classifier_hidden, 3),
        )
        return model

    if config.model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=load_backbone_weights(config.model_name))
        for layer in list(model.features.children())[:-3]:
            for param in layer.parameters():
                param.requires_grad = False

        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, config.classifier_hidden),
            nn.Hardswish(),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.classifier_hidden, 3),
        )
        return model

    raise ValueError(f"Unsupported model_name: {config.model_name}")


def unfreeze_all_features(model):
    for param in model.parameters():
        param.requires_grad = True


def build_criterion(config, class_weights_tensor, perceptual_matrix=None):
    if config.loss_name == "cross_entropy":
        return nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=config.label_smoothing,
        )
    if config.loss_name == "focal_cross_entropy":
        return FocalCrossEntropyLoss(
            weight=class_weights_tensor,
            gamma=config.focal_gamma,
            label_smoothing=config.label_smoothing,
        )
    if config.loss_name == "ldam":
        return LDAMLoss(
            class_counts=config.class_counts,
            weight=class_weights_tensor,
            max_margin=config.ldam_max_margin,
            scale=config.ldam_scale,
            label_smoothing=config.label_smoothing,
        )
    if config.loss_name == "skin_tone_ordinal":
        return SkinToneOrdinalLoss(
            weight=class_weights_tensor,
            label_smoothing=config.label_smoothing,
            margin_base=config.ordinal_margin_base,
            alpha=config.ordinal_alpha,
            beta=config.ordinal_beta,
        )
    if config.loss_name == "skin_tone_perceptual":
        return SkinTonePerceptualLoss(
            weight=class_weights_tensor,
            label_smoothing=config.label_smoothing,
            margin_base=config.perceptual_margin_base,
            alpha=config.perceptual_alpha,
            beta=config.perceptual_beta,
            perceptual_matrix=perceptual_matrix,
        )
    raise ValueError(f"Unsupported loss_name: {config.loss_name}")


def make_class_weights(y_train):
    present_classes = np.array(sorted(set(y_train)))
    computed = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=np.array(y_train),
    )
    full_weights = np.zeros(len(IDX_MAP), dtype=np.float32)
    for class_id, weight in zip(present_classes, computed):
        full_weights[class_id] = float(weight)
    return full_weights, present_classes


def compute_perceptual_margin_matrix(images, labels):
    num_classes = len(IDX_MAP)
    matrix = np.zeros((num_classes, num_classes), dtype=np.float32)
    fallback = np.zeros((num_classes, num_classes), dtype=np.float32)
    for i in range(num_classes):
        for j in range(num_classes):
            fallback[i, j] = abs(i - j) / max(num_classes - 1, 1)

    class_rgb_means = {}
    for class_id in range(num_classes):
        class_images = [img for img, label in zip(images, labels) if label == class_id]
        if not class_images:
            continue
        pixel_means = np.stack([img.mean(axis=(0, 1)) for img in class_images], axis=0)
        class_rgb_means[class_id] = pixel_means.mean(axis=0).astype(np.float32)

    class_lab_means = {}
    for class_id, rgb_mean in class_rgb_means.items():
        rgb_patch = np.clip(rgb_mean.reshape(1, 1, 3), 0, 255).astype(np.uint8)
        lab_patch = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2LAB).astype(np.float32)
        class_lab_means[class_id] = lab_patch.reshape(3)

    max_distance = 0.0
    for i in range(num_classes):
        for j in range(num_classes):
            if i in class_lab_means and j in class_lab_means:
                distance = float(np.linalg.norm(class_lab_means[i] - class_lab_means[j]))
                matrix[i, j] = distance
                max_distance = max(max_distance, distance)

    if max_distance > 0:
        matrix /= max_distance

    for i in range(num_classes):
        for j in range(num_classes):
            if matrix[i, j] == 0.0 and i != j:
                matrix[i, j] = fallback[i, j]

    return torch.tensor(matrix, dtype=torch.float32, device=DEVICE)


def run_epoch(model, loader, criterion, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    all_preds, all_labels = [], []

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


def dataset_paths(dataset_names):
    print("Downloading datasets...")
    paths = [kagglehub.dataset_download(name) for name in dataset_names]
    print("Datasets ready")
    return paths


def build_dataset(root, detector, config):
    images, labels = [], []
    stats = BuildStats()

    for root_dir, _, files in os.walk(root):
        label_str = normalize_label(os.path.basename(root_dir))
        for file_name in files:
            if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            stats.total += 1
            if stats.total % 100 == 0:
                print(f"[{config.experiment_name}] Processed {stats.total} images | kept {stats.kept}")

            if label_str is None:
                stats.skipped_no_label += 1
                continue
            image = cv2.imread(os.path.join(root_dir, file_name))
            if image is None:
                continue
            face = detector.extract_face(image)
            roi = None

            if config.use_cheek_roi:
                if face is not None:
                    roi = extract_cheeks(face)
                    if roi is None:
                        roi = extract_face_roi(face)
                        if roi is not None:
                            stats.fallback_full_face += 1
                if roi is None:
                    roi = image
                    stats.fallback_full_image += 1
                    if face is None:
                        stats.skipped_no_face += 1
                    else:
                        stats.skipped_no_roi += 1
            else:
                if face is not None:
                    roi = extract_face_roi(face)
                if roi is None:
                    roi = image
                    stats.fallback_full_image += 1
                    stats.skipped_no_face += 1

            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            roi_pil = Image.fromarray(roi_rgb).resize((config.img_size, config.img_size))
            images.append(np.array(roi_pil, dtype=np.uint8))
            labels.append(LABEL_MAP[label_str])
            stats.kept += 1
    print(f"[{config.experiment_name}] Samples collected: {stats.kept}")
    print(f"[{config.experiment_name}] Skipped no label: {stats.skipped_no_label}")
    print(f"[{config.experiment_name}] Skipped no face: {stats.skipped_no_face}")
    print(f"[{config.experiment_name}] Skipped no ROI: {stats.skipped_no_roi}")
    print(f"[{config.experiment_name}] Fallback full face: {stats.fallback_full_face}")
    print(f"[{config.experiment_name}] Fallback full image: {stats.fallback_full_image}")
    return images, labels


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_experiment(config: ExperimentConfig):
    config.materialize_paths()
    print(f"Using device: {DEVICE}")
    print(f"Experiment: {config.experiment_name}")
    print(
        f"Config | backbone={config.model_name} "
        f"| cheek_roi={config.use_cheek_roi} "
        f"| full_fine_tuning={config.full_fine_tuning}"
    )

    detector = FaceDetector()
    paths = dataset_paths(config.dataset_names)

    all_images, all_labels = [], []
    for idx, path in enumerate(paths, start=1):
        print(f"\n--- Building Dataset {idx} ---")
        images, labels = build_dataset(path, detector, config)
        all_images.extend(images)
        all_labels.extend(labels)

    if len(all_images) < 100:
        raise RuntimeError("Too few valid samples after preprocessing.")
    print(f"\nTotal samples: {len(all_images)}")
    for name, idx in LABEL_MAP.items():
        print(f"  {name}: {sum(label == idx for label in all_labels)}")
    x_train, x_temp, y_train, y_temp = train_test_split(
        all_images, all_labels, test_size=0.3, stratify=all_labels, random_state=42
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )
    print(f"\nTrain: {len(x_train)} | Val: {len(x_val)} | Test: {len(x_test)}")
    class_weights, present_classes = make_class_weights(y_train)
    class_weights_tensor = None
    if config.use_class_weights:
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    config.class_counts = np.bincount(y_train, minlength=len(IDX_MAP)).tolist()
    print(f"Class weights: {dict(zip(LABEL_MAP.keys(), class_weights.round(3)))}")
    missing_class_names = [IDX_MAP[idx] for idx in sorted(set(IDX_MAP.keys()) - set(present_classes))]
    if missing_class_names:
        print(f"Warning: missing classes in training split: {missing_class_names}")
    perceptual_matrix = compute_perceptual_margin_matrix(x_train, y_train)
    print("Perceptual margin matrix:")
    print(perceptual_matrix.cpu().numpy().round(3))

    sampler = None
    if config.use_weighted_sampler:
        sample_weights = [class_weights[label] for label in y_train]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )

    train_transform, eval_transform = make_transforms(config.img_size)
    train_dataset = SkinToneDataset(x_train, y_train, train_transform, eval_transform, is_train=True)
    val_dataset = SkinToneDataset(x_val, y_val, train_transform, eval_transform, is_train=False)
    test_dataset = SkinToneDataset(x_test, y_test, train_transform, eval_transform, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0)

    model = build_model(config).to(DEVICE)
    criterion = build_criterion(config, class_weights_tensor, perceptual_matrix)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    best_score = (-1.0, float("inf"))
    patience_counter = 0
    early_stop_patience = 8
    history = []
    start_time = time.time()

    print("\n========== Training ==========\n")

    for epoch in range(1, config.epochs + 1):
        if config.full_fine_tuning and epoch == config.warmup_epochs + 1:
            unfreeze_all_features(model)
            optimizer = optim.AdamW(
                model.parameters(),
                lr=config.learning_rate / 5,
                weight_decay=1e-4,
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=2, factor=0.5
            )
            print("Unfroze full backbone for fine-tuning")

        train_loss, train_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion)
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )

        print(
            f"Epoch {epoch:02d}/{config.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.3f}"
        )

        current_score = (val_acc, -val_loss)
        if current_score > best_score:
            best_score = current_score
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "label_map": LABEL_MAP,
                    "idx_map": IDX_MAP,
                    "img_size": config.img_size,
                    "model_name": config.model_name,
                    "classifier_hidden": config.classifier_hidden,
                    "experiment_name": config.experiment_name,
                    "use_cheek_roi": config.use_cheek_roi,
                    "full_fine_tuning": config.full_fine_tuning,
                },
                config.model_path,
            )
            print(f"Saved best model (val_acc={val_acc:.4f}, val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print("\n========== Test Set Evaluation ==========\n")

    checkpoint = torch.load(config.model_path, map_location=DEVICE)
    model = build_model(config).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    test_loss, test_acc, test_preds, test_labels = run_epoch(model, test_loader, criterion)
    label_names = [IDX_MAP[i] for i in range(3)]
    class_report = classification_report(
        test_labels,
        test_preds,
        labels=[0, 1, 2],
        target_names=label_names,
        zero_division=0,
    )
    matrix = confusion_matrix(test_labels, test_preds, labels=[0, 1, 2])

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}\n")
    print(class_report)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(f"Classes: {label_names}")
    print(matrix)

    results = {
        "config": asdict(config),
        "device": str(DEVICE),
        "total_runtime_seconds": round(time.time() - start_time, 2),
        "class_distribution": {
            name: int(sum(label == idx for label in all_labels))
            for name, idx in LABEL_MAP.items()
        },
        "split_sizes": {
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
        },
        "best_val_acc": best_score[0],
        "best_val_loss": -best_score[1],
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "perceptual_margin_matrix": perceptual_matrix.cpu().tolist(),
        "confusion_matrix": matrix.tolist(),
        "classification_report": class_report,
    }
    save_json(config.history_path, history)
    save_json(config.results_path, results)

    print(f"\nSaved history: {config.history_path}")
    print(f"Saved results: {config.results_path}")
    print(f"Saved model:   {config.model_path}")
