from pathlib import Path
import os
import logging
import re
import time

import cv2
import joblib
import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, jsonify, render_template, request
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEBAPP_DIR = Path(__file__).resolve().parent
# Perceptual-loss skin-tone checkpoint (trained via trainCnn_no_cheeks.py).
SKIN_CNN_MODEL_PATH = PROJECT_ROOT / "skinToneCNN" / "ablation_results" / "ablation_large_face_fullft.pth"
SKIN_DNN_PROTO_PATH = PROJECT_ROOT / "skinToneCNN" / "deploy.prototxt"
SKIN_DNN_MODEL_PATH = PROJECT_ROOT / "skinToneCNN" / "res10_300x300_ssd_iter_140000.caffemodel"
UNDERTONE_SVM_PATH = PROJECT_ROOT / "undertoneSvm" / "undertone_svm.pkl"

SKINTONE_CONF_THRESHOLD = 0.50
UNDERTONE_CONF_THRESHOLD = 0.60

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("webapp")


def load_env_file(env_path: Path):
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_env_file(PROJECT_ROOT / ".env")
load_env_file(WEBAPP_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "3"))
GEMINI_BACKOFF_SECONDS = float(os.getenv("GEMINI_BACKOFF_SECONDS", "1.0"))
RECOMMENDATION_CACHE_TTL_SEC = int(os.getenv("RECOMMENDATION_CACHE_TTL_SEC", "900"))


class FaceDetector:
    def __init__(self, prototxt_path: Path, model_path: Path, conf_threshold: float = 0.3):
        self.conf_threshold = conf_threshold
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.net = None
        if prototxt_path.exists() and model_path.exists():
            self.net = cv2.dnn.readNetFromCaffe(str(prototxt_path), str(model_path))

    def extract_face(self, image: np.ndarray):
        if image is None:
            return None
        if self.net is not None:
            face = self._extract_face_dnn(image)
            if face is not None:
                return face
        return self._extract_face_haar(image)

    def _extract_face_dnn(self, image: np.ndarray):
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
        confidence = float(detections[best_idx, 2])
        if confidence < self.conf_threshold:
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

    def _extract_face_haar(self, image: np.ndarray):
        resized = cv2.resize(image, (500, 500))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.haar.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=3, minSize=(30, 30)
        )
        if len(faces) == 0:
            return None
        x, y, w, h = faces[0]
        face = resized[y : y + h, x : x + w]
        return face if face.size > 0 else None


def extract_cheeks(face: np.ndarray):
    h, w = face.shape[:2]
    left = face[int(h * 0.45) : int(h * 0.70), int(w * 0.15) : int(w * 0.40)]
    right = face[int(h * 0.45) : int(h * 0.70), int(w * 0.60) : int(w * 0.85)]
    if left.size == 0 or right.size == 0:
        return None
    roi = np.concatenate([left, right], axis=1)
    if roi.shape[0] < 10 or roi.shape[1] < 10:
        return None
    return roi


def build_model(model_name: str = "mobilenet_v3_large", hidden_size: int = 256):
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

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, hidden_size),
        nn.Hardswish(),
        nn.Dropout(p=0.25),
        nn.Linear(hidden_size, 3),
    )
    return model


def infer_model_config(checkpoint: dict):
    state_dict = checkpoint["model_state"]
    model_name = checkpoint.get("model_name")

    if model_name == "resnet50" or "fc.0.weight" in state_dict:
        hidden_size = int(
            checkpoint.get("classifier_hidden", state_dict["fc.0.weight"].shape[0])
        )
        return "resnet50", hidden_size

    if model_name == "efficientnet_b0" or "classifier.1.weight" in state_dict:
        hidden_size = int(
            checkpoint.get("classifier_hidden", state_dict["classifier.1.weight"].shape[0])
        )
        return "efficientnet_b0", hidden_size

    hidden_size = int(checkpoint.get("classifier_hidden", state_dict["classifier.0.weight"].shape[0]))
    in_features = int(state_dict["classifier.0.weight"].shape[1])
    if model_name is None:
        model_name = "mobilenet_v3_small" if in_features <= 576 else "mobilenet_v3_large"
    return model_name, hidden_size


class SkinToneCnnPredictor:
    def __init__(self):
        if not SKIN_CNN_MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing skin tone CNN model: {SKIN_CNN_MODEL_PATH}")

        self.detector = FaceDetector(SKIN_DNN_PROTO_PATH, SKIN_DNN_MODEL_PATH)
        checkpoint = torch.load(SKIN_CNN_MODEL_PATH, map_location=DEVICE)
        experiment_name = str(checkpoint.get("experiment_name", "")).strip().lower()
        allowed_perceptual_experiments = {"ablation_large_face_fullft", "resnet50_perceptual"}
        if experiment_name and experiment_name not in allowed_perceptual_experiments:
            raise ValueError(
                "Configured skin tone checkpoint is not a perceptual-loss experiment. "
                f"Found experiment_name='{experiment_name}'."
            )
        img_size = int(checkpoint["img_size"])
        self.idx_map = checkpoint["idx_map"]
        model_name, hidden_size = infer_model_config(checkpoint)

        self.model = build_model(model_name=model_name, hidden_size=hidden_size).to(DEVICE)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def predict(self, image_bgr: np.ndarray):
        face = self.detector.extract_face(image_bgr)
        if face is None:
            return {"ok": False, "error": "No face detected for skin tone model."}

        roi = extract_cheeks(face)
        if roi is None:
            return {"ok": False, "error": "Could not extract cheeks for skin tone model."}

        roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        tensor = self.transform(roi_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        idx = int(np.argmax(probs))
        prediction = self.idx_map[idx]
        confidence = float(probs[idx])
        probabilities = {self.idx_map[i]: float(probs[i]) for i in range(len(probs))}

        return {
            "ok": True,
            "prediction": prediction if confidence >= SKINTONE_CONF_THRESHOLD else "Uncertain tone",
            "confidence": confidence,
            "probabilities": probabilities,
            "threshold": SKINTONE_CONF_THRESHOLD,
        }


class UndertoneSvmPredictor:
    def __init__(self):
        if not UNDERTONE_SVM_PATH.exists():
            raise FileNotFoundError(f"Missing undertone SVM model: {UNDERTONE_SVM_PATH}")
        self.model = joblib.load(UNDERTONE_SVM_PATH)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _extract_face(self, image: np.ndarray):
        resized = cv2.resize(image, (500, 500))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=3, minSize=(30, 30)
        )
        if len(faces) == 0:
            return None
        x, y, w, h = faces[0]
        face = resized[y : y + h, x : x + w]
        return face if face.size > 0 else None

    @staticmethod
    def _lab_statistics(roi: np.ndarray):
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        _, a_channel, b_channel = cv2.split(lab)
        mean_a = float(np.mean(a_channel))
        mean_b = float(np.mean(b_channel))
        std_a = float(np.std(a_channel))
        std_b = float(np.std(b_channel))
        return mean_a, mean_b, std_a, std_b

    def predict(self, image_bgr: np.ndarray):
        face = self._extract_face(image_bgr)
        if face is None:
            return {"ok": False, "error": "No face detected for undertone model."}

        roi = extract_cheeks(face)
        if roi is None:
            return {"ok": False, "error": "Could not extract cheeks for undertone model."}

        mean_a, mean_b, std_a, std_b = self._lab_statistics(roi)
        features = np.array([[mean_a, mean_b, std_a, std_b]], dtype=np.float32)
        prediction = self.model.predict(features)[0]
        confidence = float(np.max(self.model.predict_proba(features)))

        if confidence < UNDERTONE_CONF_THRESHOLD:
            prediction = "Low confidence - retake image"

        return {
            "ok": True,
            "prediction": str(prediction),
            "confidence": confidence,
            "threshold": UNDERTONE_CONF_THRESHOLD,
        }


class ProductRecommender:
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self.max_retries = max(0, GEMINI_MAX_RETRIES)
        self.backoff_seconds = max(0.1, GEMINI_BACKOFF_SECONDS)
        self.cache_ttl_sec = max(30, RECOMMENDATION_CACHE_TTL_SEC)
        self.cache = {}

    def _cache_key(self, skin_tone: str, undertone: str):
        return (skin_tone.strip().lower(), undertone.strip().lower())

    def _get_cached(self, skin_tone: str, undertone: str):
        key = self._cache_key(skin_tone, undertone)
        cached = self.cache.get(key)
        if not cached:
            return None
        if time.time() > cached["expires_at"]:
            self.cache.pop(key, None)
            return None
        return dict(cached["value"])

    def _set_cached(self, skin_tone: str, undertone: str, value: dict):
        key = self._cache_key(skin_tone, undertone)
        self.cache[key] = {
            "expires_at": time.time() + self.cache_ttl_sec,
            "value": dict(value),
        }

    def _sanitize_text(self, text: str):
        if not text:
            return text
        text = re.sub(r"(key=)[^&\s]+", r"\1***REDACTED***", text, flags=re.IGNORECASE)
        text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "***REDACTED_API_KEY***", text)
        return text

    def recommend(self, skin_tone: str, undertone: str):
        logger.info(
            "Recommendation request received | skin_tone=%s | undertone=%s",
            skin_tone,
            undertone,
        )
        cached = self._get_cached(skin_tone, undertone)
        if cached is not None:
            logger.info("Recommendation cache hit | source=%s", cached.get("source", "unknown"))
            return cached
        logger.info("Recommendation cache miss")

        if self.api_key:
            try:
                text, used_model = self._recommend_with_gemini(skin_tone, undertone)
                if text:
                    logger.info("Gemini API calling is ACTIVE | status=success | model=%s", used_model)
                    result = {"ok": True, "source": "gemini", "text": text}
                    if used_model and used_model != self.model:
                        result["warning"] = f"Configured model unavailable. Used {used_model}."
                    self._set_cached(skin_tone, undertone, result)
                    return result
            except Exception as exc:
                safe_reason = self._sanitize_text(str(exc))
                logger.warning("Gemini API calling is ACTIVE | status=failed | reason=%s", safe_reason)
                result = {
                    "ok": True,
                    "source": "fallback",
                    "text": self._fallback_recommendation(skin_tone, undertone),
                    "warning": "Gemini call failed; local recommendation used.",
                }
                self._set_cached(skin_tone, undertone, result)
                return result

        logger.info("Gemini API calling is INACTIVE | reason=GEMINI_API_KEY missing")
        result = {
            "ok": True,
            "source": "fallback",
            "text": self._fallback_recommendation(skin_tone, undertone),
            "warning": "GEMINI_API_KEY not set; using local recommendations.",
        }
        self._set_cached(skin_tone, undertone, result)
        return result

    @staticmethod
    def _normalize_model_name(name: str):
        return name.removeprefix("models/").strip()

    def _generate_with_model(self, model_name: str, prompt: str):
        model_name = self._normalize_model_name(model_name)
        logger.info("Gemini API call attempt | model=%s", model_name)
        url = f"{self.base_url}/models/{model_name}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 220},
        }
        delay = self.backoff_seconds

        for attempt in range(self.max_retries + 1):
            response = requests.post(url, json=payload, timeout=20)
            status = response.status_code

            if status < 400:
                data = response.json()
                candidates = data.get("candidates", [])
                if not candidates:
                    return ""
                parts = candidates[0].get("content", {}).get("parts", [])
                texts = [p.get("text", "") for p in parts if p.get("text")]
                return "\n".join(texts).strip()

            if status == 404:
                raise requests.HTTPError("HTTP 404 model not found", response=response)

            should_retry = status == 429 or 500 <= status < 600
            if should_retry and attempt < self.max_retries:
                logger.warning(
                    "Gemini call retrying | model=%s | status=%s | attempt=%s/%s | wait=%.1fs",
                    model_name,
                    status,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
                delay *= 2
                continue

            if should_retry:
                raise RuntimeError(
                    f"Gemini request failed after retries | status={status} | model={model_name}"
                )
            raise RuntimeError(f"Gemini request failed | status={status} | model={model_name}")

        raise RuntimeError("Gemini request failed unexpectedly")

    def _fetch_available_models(self):
        url = f"{self.base_url}/models?key={self.api_key}"
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        data = response.json()
        available = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods", [])
            if "generateContent" in methods:
                name = self._normalize_model_name(item.get("name", ""))
                if name:
                    available.append(name)
        return available

    def _recommend_with_gemini(self, skin_tone: str, undertone: str):
        prompt = (
            "You are a skincare assistant. "
            f"User skin tone: {skin_tone}. User undertone: {undertone}. "
            "Give concise recommendations in simple bullets for: "
            "face serum, sunscreen, moisturizer, cleanser, and optional makeup shade direction. "
            "Avoid medical claims. Keep it under 140 words."
        )
        preferred_models = [
            self._normalize_model_name(self.model),
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-flash-latest",
            "gemini-1.5-pro-latest",
        ]

        tried = set()
        for model_name in preferred_models:
            if not model_name or model_name in tried:
                continue
            tried.add(model_name)
            try:
                text = self._generate_with_model(model_name, prompt)
                if text:
                    return text, model_name
            except requests.HTTPError as http_error:
                if http_error.response is None or http_error.response.status_code != 404:
                    raise

        available_models = self._fetch_available_models()
        for model_name in available_models:
            if model_name in tried:
                continue
            text = self._generate_with_model(model_name, prompt)
            if text:
                return text, model_name

        return "", ""

    @staticmethod
    def _fallback_recommendation(skin_tone: str, undertone: str):
        undertone = undertone.lower()
        skin_tone = skin_tone.lower()

        if "warm" in undertone:
            serum = "Vitamin C serum in the morning."
            shade = "Choose warm/golden undertone foundation shades."
        elif "cool" in undertone:
            serum = "Niacinamide + hyaluronic acid serum."
            shade = "Choose cool/neutral pink-beige foundation shades."
        else:
            serum = "Niacinamide serum (balanced daily option)."
            shade = "Choose neutral undertone foundation shades."

        if "dark" in skin_tone:
            sunscreen = "Broad-spectrum SPF 50, gel or invisible formula (no white cast)."
        else:
            sunscreen = "Broad-spectrum SPF 50, lightweight non-greasy formula."

        return (
            f"Face serum: {serum}\n"
            f"Sunscreen: {sunscreen}\n"
            "Moisturizer: Ceramide-based, non-comedogenic.\n"
            "Cleanser: Gentle low-foam cleanser, no harsh fragrance.\n"
            f"Shade direction: {shade}"
        )


skin_tone_predictor = SkinToneCnnPredictor()
undertone_predictor = UndertoneSvmPredictor()
product_recommender = ProductRecommender(GEMINI_API_KEY, GEMINI_MODEL)
if GEMINI_API_KEY:
    logger.info("Gemini API configured | model_preference=%s", GEMINI_MODEL)
else:
    logger.info("Gemini API not configured | set GEMINI_API_KEY to enable live calls")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "Missing image file."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"ok": False, "error": "No file selected."}), 400

    data = file.read()
    if not data:
        return jsonify({"ok": False, "error": "Empty file."}), 400

    image_arr = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(image_arr, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"ok": False, "error": "Invalid image format."}), 400

    skin_result = skin_tone_predictor.predict(image)
    undertone_result = undertone_predictor.predict(image)
    skin_label = skin_result.get("prediction", "") if skin_result.get("ok") else ""
    undertone_label = undertone_result.get("prediction", "") if undertone_result.get("ok") else ""
    recommendations = None
    if skin_label and undertone_label:
        recommendations = product_recommender.recommend(skin_label, undertone_label)
        if recommendations:
            logger.info(
                "Recommendation pipeline complete | source=%s",
                recommendations.get("source", "unknown"),
            )

    return jsonify(
        {
            "ok": True,
            "skin_tone": skin_result,
            "undertone": undertone_result,
            "recommendations": recommendations,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
