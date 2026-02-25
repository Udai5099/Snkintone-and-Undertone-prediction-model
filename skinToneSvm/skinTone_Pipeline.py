import os
import cv2
import numpy as np
import kagglehub
import joblib

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils import shuffle
from imblearn.over_sampling import SMOTE

# --------------------------------------------------
# Download Datasets
# --------------------------------------------------

print("Downloading datasets...")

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
# FIX: Lowered confidence threshold from 0.6 → 0.3
# to avoid rejecting valid dark-skinned faces (DNN bias)
# --------------------------------------------------

def extract_face(image):

    orig_h, orig_w = image.shape[:2]
    small = cv2.resize(image, (300, 300))
    h, w = small.shape[:2]

    blob = cv2.dnn.blobFromImage(
        small,
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):

        conf = detections[0, 0, i, 2]

        # FIX: Lowered from 0.6 → 0.3 to reduce bias against dark faces
        if conf > 0.3:

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")

            # Scale back to original image size
            x1 = int(x1 * orig_w / 300)
            x2 = int(x2 * orig_w / 300)
            y1 = int(y1 * orig_h / 300)
            y2 = int(y2 * orig_h / 300)

            # Clamp to image bounds
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(orig_w, x2)
            y2 = min(orig_h, y2)

            face = image[y1:y2, x1:x2]

            if face.size == 0:
                return None

            return face

    return None

# --------------------------------------------------
# Lighting Normalization
# FIX: Reduced CLAHE aggressiveness (clipLimit 3.0 → 1.5)
# to preserve dark skin tone signal instead of washing it out
# --------------------------------------------------

def normalize_lighting(roi):

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # FIX: clipLimit 3.0 → 1.5, tileGridSize (8,8) → (4,4)
    # Aggressive CLAHE was brightening dark skin to look like medium
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    L = clahe.apply(L)

    return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)

# --------------------------------------------------
# Cheek ROI Extraction
# --------------------------------------------------

def extract_cheeks(face):

    h, w, _ = face.shape

    left  = face[int(h * 0.45):int(h * 0.7),
                 int(w * 0.15):int(w * 0.4)]

    right = face[int(h * 0.45):int(h * 0.7),
                 int(w * 0.6):int(w * 0.85)]

    if left.size == 0 or right.size == 0:
        return None

    try:
        roi = np.concatenate([left, right], axis=1)
    except Exception:
        return None

    if roi.shape[0] < 10 or roi.shape[1] < 10:
        return None

    roi = normalize_lighting(roi)

    return roi

# --------------------------------------------------
# Feature Extraction
# FIX: Added ITA angle, A-channel mean, and V lower-quartile
# ITA (Individual Typology Angle) is designed for skin tone — lower = darker
# --------------------------------------------------

def extract_features(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B_ch = cv2.split(lab)

    Bc, Gc, Rc = cv2.split(roi)

    rb_ratio = np.mean(Rc.astype(np.float32)) / (np.mean(Bc.astype(np.float32)) + 1e-5)

    # ITA = arctan((L - 50) / b) in degrees
    # Low ITA → dark skin, High ITA → light skin
    L_mean  = np.mean(L.astype(np.float32))
    B_mean  = np.mean(B_ch.astype(np.float32)) - 128.0   # LAB B is offset by 128
    ita     = np.degrees(np.arctan2((L_mean - 50.0), (B_mean + 1e-5)))

    return [
        np.mean(H),                         # Hue mean
        np.std(H),                          # Hue std
        np.mean(S),                         # Saturation mean
        np.std(S),                          # Saturation std
        np.mean(V),                         # Value/Brightness mean
        np.percentile(V, 25),               # NEW: lower-quartile brightness (better for dark)
        np.mean(L),                         # LAB L mean
        np.std(L),                          # LAB L std
        rb_ratio,                           # Red/Blue ratio
        ita,                                # NEW: ITA angle
        np.mean(A.astype(np.float32)),      # NEW: LAB A channel (redness/greenness)
        np.mean(B_ch.astype(np.float32)),   # NEW: LAB B channel (yellow/blue)
    ]

# --------------------------------------------------
# Label Normalization
# --------------------------------------------------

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
# Dataset Builder
# --------------------------------------------------

def build_dataset(root):

    X, y = [], []
    counter = 0
    skipped_no_label  = 0
    skipped_no_face   = 0
    skipped_no_cheek  = 0

    for root_dir, dirs, files in os.walk(root):
        for file in files:

            if not file.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            counter += 1

            if counter % 50 == 0:
                print(f"  Processed {counter} images  (collected {len(X)})...")

            img_path = os.path.join(root_dir, file)
            image    = cv2.imread(img_path)

            if image is None:
                continue

            label = normalize_label(os.path.basename(root_dir))
            if label is None:
                skipped_no_label += 1
                continue

            face = extract_face(image)
            if face is None:
                skipped_no_face += 1
                continue

            roi = extract_cheeks(face)
            if roi is None:
                skipped_no_cheek += 1
                continue

            X.append(extract_features(roi))
            y.append(label)

    print(f"\n  Samples collected from {root}: {len(X)}")
    print(f"  Skipped (no label):  {skipped_no_label}")
    print(f"  Skipped (no face):   {skipped_no_face}")
    print(f"  Skipped (no cheek):  {skipped_no_cheek}")

    return np.array(X, dtype=np.float32), np.array(y)

# --------------------------------------------------
# Build Both Datasets
# --------------------------------------------------

print("\n--- Building Dataset 1 ---")
X1, y1 = build_dataset(path1)

print("\n--- Building Dataset 2 ---")
X2, y2 = build_dataset(path2)

X = np.vstack([X1, X2])
y = np.hstack([y1, y2])

print(f"\nCombined dataset: {len(X)} samples")
print("Class distribution before balancing:")
for cls in np.unique(y):
    print(f"  {cls}: {sum(y == cls)}")

# --------------------------------------------------
# Handle NaN/Inf in features
# --------------------------------------------------

X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# --------------------------------------------------
# Oversampling with SMOTE
# FIX: Replaced simple resample() with SMOTE
# SMOTE generates synthetic interpolated samples, not duplicates
# This gives the SVM real decision boundary signal for dark class
# --------------------------------------------------

print("\nApplying SMOTE balancing...")
print("Class counts before SMOTE:")
for cls in np.unique(y):
    print(f"  {cls}: {sum(y == cls)}")

# k_neighbors=3 is safer when dark class count is small
sm = SMOTE(random_state=42, k_neighbors=3)
X, y = sm.fit_resample(X, y)

print("\nClass counts after SMOTE:")
for cls in np.unique(y):
    print(f"  {cls}: {sum(y == cls)}")

# --------------------------------------------------
# Shuffle
# --------------------------------------------------

X, y = shuffle(X, y, random_state=42)

# --------------------------------------------------
# Train / Test Split (stratified)
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y        # ensures class balance in both splits
)

# --------------------------------------------------
# Feature Scaling
# --------------------------------------------------

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# --------------------------------------------------
# Train SVM
# FIX: C=10 gives tighter margins → better dark class boundary
# class_weight="balanced" still applied as extra safety
# --------------------------------------------------

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    probability=True,
    class_weight="balanced",
    random_state=42
)

print("\nTraining SVM...")
model.fit(X_train, y_train)

# --------------------------------------------------
# Cross-Validation Score
# --------------------------------------------------

print("\nRunning 5-fold cross-validation on training set...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
print(f"CV F1-macro scores: {cv_scores}")
print(f"Mean CV F1-macro:   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# --------------------------------------------------
# Save Model & Scaler
# --------------------------------------------------

joblib.dump(model,  "skintone_svm_final.pkl")
joblib.dump(scaler, "skintone_scaler_final.pkl")
print("\nModel and scaler saved ✅")

# --------------------------------------------------
# Evaluation
# --------------------------------------------------

preds = model.predict(X_test)

print("\n========== Evaluation ==========\n")
print(classification_report(y_test, preds))

print("Confusion Matrix (rows=actual, cols=predicted):")
print(f"Classes: {model.classes_}")
print(confusion_matrix(y_test, preds, labels=model.classes_))

# --------------------------------------------------
# Inference Helper Function
# --------------------------------------------------

def predict_skin_tone(image_path):
    """
    Predict skin tone from an image file path.
    Returns: (label, confidence_dict) or (None, None) on failure.
    """

    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return None, None

    face = extract_face(image)
    if face is None:
        print("No face detected.")
        return None, None

    roi = extract_cheeks(face)
    if roi is None:
        print("Could not extract cheek ROI.")
        return None, None

    features = np.array(extract_features(roi), dtype=np.float32).reshape(1, -1)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    features = scaler.transform(features)

    label        = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence   = dict(zip(model.classes_, probabilities))

    return label, confidence


# --------------------------------------------------
# Quick demo (uncomment to test on a single image)
# --------------------------------------------------

# label, conf = predict_skin_tone("test_face.jpg")
# if label:
#     print(f"\nPredicted: {label}")
#     print(f"Confidence: { {k: f'{v:.2%}' for k, v in conf.items()} }")