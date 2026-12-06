"""Project-local paths and defaults shared by all entry points."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
TEST = ROOT / "test_images"
MODELS = ROOT / "models"
RECORDS = ROOT / "records"
CAMERA = 0
DETECTION_WIDTH = 640
DETECTION_SCORE = 0.7
THRESHOLDS = {
    ("sface", "yunet"): 0.45,
    ("sface", "haar"): 0.70,
    ("lbph", "yunet"): 45.0,
    ("lbph", "haar"): 65.0,
}
MODEL_ROOT = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
MODEL_FILES = {
    "yunet": (
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "sface": (
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}
