from pipeline import (
    AVAILABLE_PREPROCESSING,
    FaceDetector,
    apply_preprocessing,
    extract_cheeks,
)


def extract_face_haar(image, cascade=None):
    detector = FaceDetector()
    if cascade is not None:
        detector.haar = cascade
    return detector._extract_face_haar(image)
