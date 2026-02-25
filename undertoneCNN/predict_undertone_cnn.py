gitimport argparse
import cv2
import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms

from pipeline import (
    AVAILABLE_PREPROCESSING,
    FaceDetector,
    apply_preprocessing,
    extract_cheeks,
)


MODEL_PATH = "undertone_cnn.pth"
CONF_THRESHOLD = 0.50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(hidden_size=128):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, hidden_size),
        nn.Hardswish(),
        nn.Dropout(0.3),
        nn.Linear(hidden_size, 3),
    )
    return model


def predict(image_path, prep_method="none"):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    idx_to_label = checkpoint["idx_to_label"]
    img_size = int(checkpoint["img_size"])
    hidden_size = int(checkpoint.get("classifier_hidden", 128))

    model = build_model(hidden_size=hidden_size).to(DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    infer_tf = transforms.Compose(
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

    detector = FaceDetector(prototxt_path="deploy.prototxt")
    face = detector.extract_face(image)
    if face is None:
        print("No face detected")
        return

    roi = extract_cheeks(face)
    if roi is None:
        print("Could not extract cheek ROI")
        return

    roi = apply_preprocessing(roi, prep_method)
    roi_pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    tensor = infer_tf(roi_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

    idx = int(np.argmax(probs))
    pred = idx_to_label[idx]
    conf = float(probs[idx])

    print(f"\nImage: {image_path}")
    print(f"Preprocessing: {prep_method}")
    if conf < CONF_THRESHOLD:
        print(f"Prediction: Low confidence ({conf:.3f})")
    else:
        print(f"Prediction: {pred}")
        print(f"Confidence: {conf:.3f}")

    print("Class probabilities:")
    for i in range(3):
        print(f"  {idx_to_label[i]:<8} {probs[i]:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="udai.jpeg")
    parser.add_argument(
        "--prep",
        default="none",
        choices=AVAILABLE_PREPROCESSING,
        help="Preprocessing method",
    )
    args = parser.parse_args()
    predict(args.image, args.prep)
