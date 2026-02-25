import os
import cv2
import numpy as np
import kagglehub
import joblib

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --------------------------------------------------
# STEP 1 — Download UTKFace via KaggleHub
# --------------------------------------------------

print("Downloading UTKFace dataset...")

dataset_path = kagglehub.dataset_download("jangedoo/utkface-new")

print("Dataset downloaded to:", dataset_path)

# --------------------------------------------------
# STEP 2 — Load Face Detector
# --------------------------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# --------------------------------------------------
# STEP 3 — Face Extraction
# --------------------------------------------------

def extract_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None

    x, y, w, h = faces[0]
    return image[y:y+h, x:x+w]

# --------------------------------------------------
# STEP 4 — Cheek ROI Extraction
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
# STEP 5 — LAB Feature Extraction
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
# STEP 6 — Automatic Undertone Labeling
# --------------------------------------------------

def assign_undertone(mean_a, mean_b, threshold=5):
    if mean_b > mean_a + threshold:
        return "warm"
    elif mean_a > mean_b + threshold:
        return "cool"
    else:
        return "neutral"

# --------------------------------------------------
# STEP 7 — Build Dataset
# --------------------------------------------------

def build_dataset(image_root):

    features = []
    labels = []

    print("Processing images...")

    image_count = 0

    for root, dirs, files in os.walk(image_root):
        for file in files:

            if not (file.endswith(".jpg") or file.endswith(".png")):
                continue

            path = os.path.join(root, file)
            image = cv2.imread(path)

            if image is None:
                continue

            face = extract_face(image)
            if face is None:
                continue

            roi = extract_cheeks(face)

            mean_a, mean_b, std_a, std_b = lab_statistics(roi)

            label = assign_undertone(mean_a, mean_b)

            feature_vector = [mean_a, mean_b, std_a, std_b]

            features.append(feature_vector)
            labels.append(label)

            image_count += 1

            if image_count % 500 == 0:
                print(f"{image_count} images processed...")

    print("Total valid samples:", image_count)

    return np.array(features), np.array(labels)

# --------------------------------------------------
# STEP 8 — Run Pipeline
# --------------------------------------------------

if __name__ == "__main__":

    X, y = build_dataset(dataset_path)

    print("Feature matrix shape:", X.shape)

    if len(X) == 0:
        print("No faces detected. Exiting.")
        exit()

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --------------------------------------------------
    # STEP 9 — Train SVM
    # --------------------------------------------------

    print("\nTraining SVM...")
    model = SVC(kernel="rbf", probability=True)
    model.fit(X_train, y_train)
    
    joblib.dump(model, "undertone_svm.pkl")
    print("Undertone model saved ✅")


    # --------------------------------------------------
    # STEP 10 — Evaluate
    # --------------------------------------------------

    print("\nEvaluating model...")
    predictions = model.predict(X_test)

    print(classification_report(y_test, predictions))

    print("\nTraining Complete ✅")
