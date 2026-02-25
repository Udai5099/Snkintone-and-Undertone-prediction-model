import os
import cv2
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils import shuffle
from imblearn.over_sampling import SMOTE

# --------------------------------------------------
# Config
# --------------------------------------------------

RF_MODEL_PATH  = "skintone_rf.pkl"
LABEL_MAP      = {"light": 0, "medium": 1, "dark": 2}
IDX_MAP        = {v: k for k, v in LABEL_MAP.items()}

# --------------------------------------------------
# Dataset paths — update to your local extracted folders
# --------------------------------------------------

path1 = r"C:\Users\KIIT0001\.cache\kagglehub\datasets\ducnguyen168\dataset-skin-tone\versions\1"
path2 = r"C:\Users\KIIT0001\.cache\kagglehub\datasets\adityakammati\skintone-dataset\versions\1"

# --------------------------------------------------
# Load DNN Face Detector
# --------------------------------------------------

net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# --------------------------------------------------
# Face Detection
# Threshold 0.3 to avoid missing dark-skinned faces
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
# Lighting Normalization
# Gentle CLAHE — preserves dark skin signal
# --------------------------------------------------

def normalize_lighting(roi):
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    L = clahe.apply(L)
    return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)

# --------------------------------------------------
# Cheek ROI Extraction
# --------------------------------------------------

def extract_cheeks(face):

    h, w, _ = face.shape
    left  = face[int(h*0.45):int(h*0.7), int(w*0.15):int(w*0.4)]
    right = face[int(h*0.45):int(h*0.7), int(w*0.6):int(w*0.85)]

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
# Feature Extraction — 12 handcrafted features
# ITA angle is purpose-built for skin tone discrimination
# --------------------------------------------------

def extract_features(roi):

    roi = normalize_lighting(roi)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B_ch = cv2.split(lab)

    Bc, Gc, Rc = cv2.split(roi)
    rb_ratio = np.mean(Rc.astype(np.float32)) / (np.mean(Bc.astype(np.float32)) + 1e-5)

    # ITA (Individual Typology Angle) — low = dark, high = light
    L_mean = np.mean(L.astype(np.float32))
    B_mean = np.mean(B_ch.astype(np.float32)) - 128.0
    ita    = np.degrees(np.arctan2((L_mean - 50.0), (B_mean + 1e-5)))

    return np.array([
        np.mean(H),   np.std(H),               # Hue
        np.mean(S),   np.std(S),               # Saturation
        np.mean(V),   np.percentile(V, 25),    # Brightness + lower quartile
        np.mean(L),   np.std(L),               # LAB Lightness
        rb_ratio,                              # Red/Blue ratio
        ita,                                   # ITA angle
        np.mean(A.astype(np.float32)),         # LAB A (redness)
        np.mean(B_ch.astype(np.float32)),      # LAB B (yellowness)
    ], dtype=np.float32)

# --------------------------------------------------
# Dataset Builder
# --------------------------------------------------

def build_dataset(root):

    X, y = [], []
    counter        = 0
    skipped_label  = 0
    skipped_face   = 0
    skipped_cheek  = 0

    for root_dir, dirs, files in os.walk(root):
        for file in files:
            if not file.lower().endswith((".jpg", ".png", ".jpeg")):
                continue

            counter += 1
            if counter % 50 == 0:
                print(f"  Processed {counter} images  (collected {len(X)})...")

            label_str = normalize_label(os.path.basename(root_dir))
            if label_str is None:
                skipped_label += 1
                continue

            image = cv2.imread(os.path.join(root_dir, file))
            if image is None:
                continue

            face = extract_face(image)
            if face is None:
                skipped_face += 1
                continue

            roi = extract_cheeks(face)
            if roi is None:
                skipped_cheek += 1
                continue

            feat = extract_features(roi)
            feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

            X.append(feat)
            y.append(LABEL_MAP[label_str])

    print(f"\n  Collected : {len(X)}")
    print(f"  Skipped (no label) : {skipped_label}")
    print(f"  Skipped (no face)  : {skipped_face}")
    print(f"  Skipped (no cheek) : {skipped_cheek}")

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

print(f"\nTotal samples : {len(X)}")
print("Class distribution:")
for name, idx in LABEL_MAP.items():
    print(f"  {name} : {sum(y == idx)}")

# --------------------------------------------------
# Train / Val / Test Split (stratified)
# 70% train | 15% val | 15% test
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(f"\nTrain : {len(X_train)} | Val : {len(X_val)} | Test : {len(X_test)}")

# --------------------------------------------------
# SMOTE on training set only
# --------------------------------------------------

print("\nApplying SMOTE on training set...")
print("Before SMOTE:")
for name, idx in LABEL_MAP.items():
    print(f"  {name} : {sum(y_train == idx)}")

sm = SMOTE(random_state=42, k_neighbors=3)
X_train, y_train = sm.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
for name, idx in LABEL_MAP.items():
    print(f"  {name} : {sum(y_train == idx)}")

X_train, y_train = shuffle(X_train, y_train, random_state=42)

# --------------------------------------------------
# Train Random Forest
# --------------------------------------------------

label_names = [IDX_MAP[i] for i in range(3)]

rf_model = RandomForestClassifier(
    n_estimators=500,        # 500 trees for stable predictions
    max_depth=None,          # grow full trees
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",     # sqrt(n_features) per split — standard for RF
    class_weight="balanced", # extra safety on top of SMOTE
    n_jobs=-1,               # use all CPU cores
    random_state=42
)

print("\nTraining Random Forest (500 trees)...")
rf_model.fit(X_train, y_train)

# --------------------------------------------------
# Validation Set Check
# --------------------------------------------------

val_preds    = rf_model.predict(X_val)
val_acc      = accuracy_score(y_val, val_preds)
val_f1_macro = f1_score(y_val, val_preds, average="macro")

print(f"\nValidation Accuracy : {val_acc:.4f}")
print(f"Validation F1 Macro : {val_f1_macro:.4f}")

# --------------------------------------------------
# 5-Fold Cross Validation
# --------------------------------------------------

print("\nRunning 5-fold cross-validation on training set...")
cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(rf_model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
print(f"CV F1-macro per fold : {cv_scores.round(4)}")
print(f"Mean : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# --------------------------------------------------
# Save Model
# --------------------------------------------------

joblib.dump(rf_model, RF_MODEL_PATH)
print(f"\nModel saved → {RF_MODEL_PATH} ✅")

# --------------------------------------------------
# Test Set Evaluation
# --------------------------------------------------

test_preds = rf_model.predict(X_test)
test_probs = rf_model.predict_proba(X_test)

test_acc      = accuracy_score(y_test, test_preds)
test_f1_macro = f1_score(y_test, test_preds, average="macro")
test_f1_dark  = f1_score(y_test, test_preds, average=None, labels=[LABEL_MAP["dark"]])[0]

print("\n========== Test Set Results ==========\n")
print(f"Accuracy      : {test_acc:.4f}")
print(f"F1 Macro      : {test_f1_macro:.4f}")
print(f"F1 Dark Class : {test_f1_dark:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, test_preds, target_names=label_names))
print("Confusion Matrix (rows=actual, cols=predicted):")
print(f"Classes : {label_names}")
print(confusion_matrix(y_test, test_preds))

# --------------------------------------------------
# Feature Importances
# --------------------------------------------------

feat_names = [
    "H_mean", "H_std",
    "S_mean", "S_std",
    "V_mean", "V_p25",
    "L_mean", "L_std",
    "RB_ratio", "ITA",
    "A_mean",  "B_mean"
]

importances = rf_model.feature_importances_
sorted_idx  = np.argsort(importances)[::-1]

print("\n========== Feature Importances ==========\n")
for i in sorted_idx:
    bar = "█" * int(importances[i] * 60)
    print(f"  {feat_names[i]:<10}  {importances[i]:.4f}  {bar}")