import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


MODEL_PATH = "skintone_mobilenet.pth"
CONF_THRESHOLD = 0.50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent


class FaceDetector:
    def __init__(self, prototxt_path="deploy.prototxt", model_path="res10_300x300_ssd_iter_140000.caffemodel", conf_threshold=0.3):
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
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=3, minSize=(30, 30))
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


def build_model(model_name="mobilenet_v3_large", hidden_size=256):
    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.Hardswish(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden_size, 3),
        )
        return model

    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(hidden_size, 3),
        )
        return model

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.25, inplace=True),
            nn.Linear(in_features, hidden_size),
            nn.SiLU(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden_size, 3),
        )
        return model

    if model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, hidden_size),
            nn.Hardswish(),
            nn.Dropout(p=0.25),
            nn.Linear(hidden_size, 3),
        )
        return model

    raise ValueError(f"Unsupported model_name: {model_name}")


def infer_model_config(checkpoint):
    state_dict = checkpoint["model_state"]
    model_name = checkpoint.get("model_name")

    if model_name == "resnet50" or "fc.0.weight" in state_dict:
        hidden_size = int(checkpoint.get("classifier_hidden", state_dict["fc.0.weight"].shape[0]))
        return "resnet50", hidden_size

    if model_name == "efficientnet_b0" or "classifier.1.weight" in state_dict:
        hidden_size = int(checkpoint.get("classifier_hidden", state_dict["classifier.1.weight"].shape[0]))
        return "efficientnet_b0", hidden_size

    hidden_size = int(checkpoint.get("classifier_hidden", state_dict["classifier.0.weight"].shape[0]))
    in_features = int(state_dict["classifier.0.weight"].shape[1])

    if model_name is None:
        model_name = "mobilenet_v3_small" if in_features <= 576 else "mobilenet_v3_large"

    return model_name, hidden_size


def predict(image_path):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    img_size = int(checkpoint["img_size"])
    idx_map = checkpoint["idx_map"]
    model_name, hidden_size = infer_model_config(checkpoint)

    model = build_model(model_name=model_name, hidden_size=hidden_size).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    infer_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    detector = FaceDetector()
    face = detector.extract_face(image)
    if face is None:
        print("No face detected")
        return

    roi = extract_cheeks(face)
    if roi is None:
        print("Could not extract cheek ROI")
        return

    roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    tensor = infer_transform(roi_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx = int(np.argmax(probs))
    pred = idx_map[idx]
    conf = float(probs[idx])

    print(f"\nImage: {image_path}")
    if conf < CONF_THRESHOLD:
        print(f"Prediction: Uncertain tone ({conf:.3f})")
    else:
        print(f"Prediction: {pred}")
        print(f"Confidence: {conf:.3f}")

    print("Class probabilities:")
    for i in range(3):
        print(f"  {idx_map[i]:<8} {probs[i]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="udai.jpeg")
    args = parser.parse_args()
    predict(args.image)
