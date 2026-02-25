import os
import cv2
import numpy as np


AVAILABLE_PREPROCESSING = ("none", "clahe_lab", "gray_world", "gamma")


class FaceDetector:
    def __init__(self, prototxt_path="deploy.prototxt", model_path=None, conf_threshold=0.35):
        self.conf_threshold = conf_threshold
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.net = None

        if model_path is None:
            model_path = self._resolve_caffemodel_path()

        if os.path.exists(prototxt_path) and os.path.exists(model_path):
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

    def _resolve_caffemodel_path(self):
        candidates = [
            "res10_300x300_ssd_iter_140000.caffemodel",
            os.path.join("..", "skinToneCNN", "res10_300x300_ssd_iter_140000.caffemodel"),
            os.path.join("..", "skinToneRFT", "res10_300x300_ssd_iter_140000.caffemodel"),
            os.path.join("..", "skinToneSvm", "res10_300x300_ssd_iter_140000.caffemodel"),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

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
        best_conf = float(detections[best_idx, 2])
        if best_conf < self.conf_threshold:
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


def lab_stats(roi_bgr):
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)
    return float(np.mean(a_ch)), float(np.mean(b_ch))


def assign_undertone(mean_a, mean_b, threshold=5.0):
    if mean_b > mean_a + threshold:
        return "warm"
    if mean_a > mean_b + threshold:
        return "cool"
    return "neutral"


def preprocess_none(roi):
    return roi


def preprocess_clahe_lab(roi):
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    l_ch = clahe.apply(l_ch)
    merged = cv2.merge([l_ch, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def preprocess_gray_world(roi):
    roi_f = roi.astype(np.float32)
    means = np.mean(roi_f, axis=(0, 1)) + 1e-6
    avg = np.mean(means)
    roi_f[:, :, 0] *= avg / means[0]
    roi_f[:, :, 1] *= avg / means[1]
    roi_f[:, :, 2] *= avg / means[2]
    return np.clip(roi_f, 0, 255).astype(np.uint8)


def preprocess_gamma(roi, gamma=1.15):
    roi_f = roi.astype(np.float32) / 255.0
    corrected = np.power(roi_f, 1.0 / gamma)
    return np.clip(corrected * 255.0, 0, 255).astype(np.uint8)


def apply_preprocessing(roi, method="none"):
    method = (method or "none").strip().lower()

    if method == "none":
        return preprocess_none(roi)
    if method == "clahe_lab":
        return preprocess_clahe_lab(roi)
    if method == "gray_world":
        return preprocess_gray_world(roi)
    if method == "gamma":
        return preprocess_gamma(roi)

    raise ValueError(
        f"Unknown preprocessing method '{method}'. "
        f"Supported: {', '.join(AVAILABLE_PREPROCESSING)}"
    )
