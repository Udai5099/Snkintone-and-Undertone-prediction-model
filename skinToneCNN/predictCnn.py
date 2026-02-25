import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# --------------------------------------------------
# Config
# --------------------------------------------------

MODEL_PATH     = "skintone_mobilenet.pth"
CONF_THRESHOLD = 0.50
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------
# Load Checkpoint
# --------------------------------------------------

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
IMG_SIZE   = checkpoint["img_size"]
IDX_MAP    = checkpoint["idx_map"]   # {0: "light", 1: "medium", 2: "dark"}

print(f"Model loaded ✅  |  Device: {DEVICE}  |  IMG_SIZE: {IMG_SIZE}")

# --------------------------------------------------
# Rebuild Model Architecture & Load Weights
# --------------------------------------------------

def build_model():
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(256, 3)
    )
    return model

model = build_model().to(DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.eval()

# --------------------------------------------------
# Inference Transform (no augmentation)
# --------------------------------------------------

infer_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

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
# Cheek ROI Extraction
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

    # BGR → RGB → PIL
    roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    tensor  = infer_transform(roi_pil).unsqueeze(0).to(DEVICE)   # (1, C, H, W)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx   = int(np.argmax(probs))
    pred  = IDX_MAP[idx]
    conf  = probs[idx]

    print(f"\nImage      : {image_path}")

    if conf < CONF_THRESHOLD:
        print("Prediction : Uncertain Tone")
        print(f"Confidence : {round(float(conf), 3)}  (below threshold {CONF_THRESHOLD})")
    else:
        print(f"Prediction : {pred.capitalize()}")
        print(f"Confidence : {round(float(conf), 3)}")

    print("\nAll class probabilities:")
    for i, (name, prob) in enumerate(zip([IDX_MAP[j] for j in range(3)], probs)):
        bar = "█" * int(prob * 30)
        print(f"  {name:<8}  {prob:.3f}  {bar}")


# --------------------------------------------------
# Run
# --------------------------------------------------

predict("udai.jpeg")