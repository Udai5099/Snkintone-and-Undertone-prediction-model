import cv2
import numpy as np
import joblib
import os

# --------------------------------------------------
# Load Saved Model
# --------------------------------------------------

model = joblib.load("undertone_svm.pkl")
print("Model loaded ✅")

# --------------------------------------------------
# Face Detector (Haar Cascade)
# --------------------------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# --------------------------------------------------
# Face Extraction (IMPROVED)
# --------------------------------------------------

def extract_face(image):

    # ✅ Normalize size (critical for Haar)
    resized = cv2.resize(image, (500, 500))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # ✅ Contrast normalization (huge boost)
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=3,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        return None

    x, y, w, h = faces[0]

    return resized[y:y+h, x:x+w]

# --------------------------------------------------
# Cheek ROI Extraction
# --------------------------------------------------

def extract_cheeks(face):

    h, w, _ = face.shape

    left_cheek = face[int(h * 0.45):int(h * 0.7),
                      int(w * 0.15):int(w * 0.4)]

    right_cheek = face[int(h * 0.45):int(h * 0.7),
                       int(w * 0.6):int(w * 0.85)]

    roi = np.concatenate([left_cheek, right_cheek], axis=1)

    return roi

# --------------------------------------------------
# LAB Feature Extraction
# --------------------------------------------------

def lab_statistics(roi):

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    mean_a = np.mean(A)
    mean_b = np.mean(B)

    std_a = np.std(A)
    std_b = np.std(B)

    return mean_a, mean_b, std_a, std_b

# --------------------------------------------------
# Prediction Function
# --------------------------------------------------

def predict_undertone(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return "Invalid Image", 0

    face = extract_face(image)

    if face is None:
        return "No Face Detected", 0

    roi = extract_cheeks(face)

    mean_a, mean_b, std_a, std_b = lab_statistics(roi)

    features = np.array([[mean_a, mean_b, std_a, std_b]])

    prediction = model.predict(features)[0]
    confidence = np.max(model.predict_proba(features))

    # ✅ Optional reliability filter
    if confidence < 0.6:
        prediction = "Low Confidence – Retake Image"

    return prediction, confidence


# --------------------------------------------------
# Test Single Image
# --------------------------------------------------

result, conf = predict_undertone("test1.jpg")

print("\nPrediction:", result)
print("Confidence:", round(conf, 3))
