import cv2
import numpy as np
import joblib

# --------------------------------------------------
# Load Model & Scaler
# FIX: Updated filenames to match new training output
# --------------------------------------------------

model  = joblib.load("skintone_svm_final.pkl")
scaler = joblib.load("skintone_scaler_final.pkl")

print("Skin Tone Model Loaded ✅")

# --------------------------------------------------
# Confidence threshold
# Lowered slightly since SMOTE + better features
# produce more reliable probability estimates
# --------------------------------------------------

CONF_THRESHOLD = 0.50

# --------------------------------------------------
# Load DNN Face Detector
# --------------------------------------------------

net = cv2.dnn.readNetFromCaffe(
    "deploy.prototxt",
    "res10_300x300_ssd_iter_140000.caffemodel"
)

# --------------------------------------------------
# Face Detection
# FIX: Confidence threshold 0.6 → 0.3
# Reduces bias against darker-skinned faces
# --------------------------------------------------

def extract_face(image):

    orig_h, orig_w = image.shape[:2]

    small = cv2.resize(image, (300, 300))
    h, w  = small.shape[:2]

    blob = cv2.dnn.blobFromImage(
        small,
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):

        confidence = detections[0, 0, i, 2]

        # FIX: 0.6 → 0.3 to avoid missing dark-skinned faces
        if confidence > 0.3:

            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype("int")

            # Scale back to original resolution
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
# FIX: Reduced CLAHE aggressiveness
# clipLimit 3.0 → 1.5, tileGridSize (8,8) → (4,4)
# Aggressive CLAHE was washing out dark skin to look medium
# --------------------------------------------------

def normalize_lighting(roi):

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    L     = clahe.apply(L)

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
# FIX: Expanded from 6 → 12 features to match training
# Added ITA angle, LAB A/B channels, H/S std, V percentile
# Must exactly match features used during training
# --------------------------------------------------

def extract_features(roi):

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    L, A, B_ch = cv2.split(lab)

    Bc, Gc, Rc = cv2.split(roi)

    rb_ratio = np.mean(Rc.astype(np.float32)) / (np.mean(Bc.astype(np.float32)) + 1e-5)

    # ITA (Individual Typology Angle) — purpose-built for skin tone
    # Low ITA = dark, High ITA = light
    L_mean = np.mean(L.astype(np.float32))
    B_mean = np.mean(B_ch.astype(np.float32)) - 128.0   # LAB B is offset by 128
    ita    = np.degrees(np.arctan2((L_mean - 50.0), (B_mean + 1e-5)))

    return np.array([
        np.mean(H),                           # Hue mean
        np.std(H),                            # Hue std
        np.mean(S),                           # Saturation mean
        np.std(S),                            # Saturation std
        np.mean(V),                           # Brightness mean
        np.percentile(V, 25),                 # Lower-quartile brightness
        np.mean(L),                           # LAB L mean
        np.std(L),                            # LAB L std
        rb_ratio,                             # Red/Blue ratio
        ita,                                  # ITA angle
        np.mean(A.astype(np.float32)),        # LAB A channel (redness)
        np.mean(B_ch.astype(np.float32)),     # LAB B channel (yellowness)
    ], dtype=np.float32)

# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print(f"❌ Could not read image: {image_path}")
        return

    face = extract_face(image)

    if face is None:
        print("❌ No face detected")
        return

    roi = extract_cheeks(face)

    if roi is None:
        print("❌ Could not extract cheek ROI")
        return

    feat = extract_features(roi)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    feat = scaler.transform(feat.reshape(1, -1))

    probs = model.predict_proba(feat)[0]
    idx   = np.argmax(probs)
    pred  = model.classes_[idx]
    conf  = probs[idx]

    print(f"\nImage      : {image_path}")

    if conf < CONF_THRESHOLD:
        print("Prediction : Uncertain Tone")
        print(f"Confidence : {round(conf, 3)}  (below threshold of {CONF_THRESHOLD})")
    else:
        print(f"Prediction : {pred.capitalize()}")
        print(f"Confidence : {round(conf, 3)}")

    print("\nAll class probabilities:")
    for cls, prob in sorted(zip(model.classes_, probs), key=lambda x: -x[1]):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<8}  {prob:.3f}  {bar}")

# --------------------------------------------------
# Run
# --------------------------------------------------

predict("udai.jpeg")