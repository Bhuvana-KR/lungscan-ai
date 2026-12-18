"""Central configuration for LungScan AI — Lung Cancer Detection Using Faster R-CNN."""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "luna16_slices"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"

MODELS_DIR = BASE_DIR / "models"
DEFAULT_CHECKPOINT_PATH = MODELS_DIR / "trained_model.pth"

TRAINING_DIR = BASE_DIR / "training"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TRAINING_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
EVALUATION_RESULTS_PATH = ARTIFACTS_DIR / "evaluation_results.json"
TEST_PREDICTIONS_DIR = ARTIFACTS_DIR / "test_predictions"

OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"
HISTORY_DB_PATH = OUTPUTS_DIR / "detection_history.db"
ASSETS_DIR = BASE_DIR / "assets"

# Ensure key runtime directories exist
for _dir in (
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SAMPLES_DIR,
    MODELS_DIR,
    ARTIFACTS_DIR,
    TEST_PREDICTIONS_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    ASSETS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# Academic & Project Metadata
PROJECT_INFO = {
    "app_name": "LungScan AI",
    "subtitle": "Intelligent Lung Nodule Detection System Powered by Faster R-CNN",
    "project_title": "Lung Cancer Detection Using Faster R-CNN",
    "student_name": "Bhuvana K R",
    "usn": "4PS24CI006",
    "institution": "PES College of Engineering, Mandya",
    "department": "Computer Science and Engineering (AI&ML)",
    "academic_year": "2026–2027",
    "problem_statement": (
        "A research institute wants to identify suspicious lung regions from CT scan images."
    ),
    "model_architecture": "Faster R-CNN (ResNet-50 + Feature Pyramid Network)",
    "dataset_name": "LUNA16 (Lung Nodule Analysis 2016) — 2D Axial CT Slices",
    "dataset_repo": "H-Huang/LUNA16_segmentation_data",
    "dataset_license": "CC-BY-4.0",
}

MEDICAL_DISCLAIMER = (
    "This application is developed for academic and research purposes only. It identifies "
    "suspicious regions in lung CT images using an experimental deep learning model. It is "
    "not a clinically validated diagnostic system and must not be used to diagnose, rule out, "
    "or make treatment decisions about lung cancer. All findings require evaluation by "
    "qualified medical professionals."
)

# Model & Classes
CLASSES = ["__background__", "Suspicious Nodule"]
NUM_CLASSES = len(CLASSES)
LABEL_DISPLAY_NAME = "Suspicious Region Detected"

# CT Preprocessing & Lung Windowing (for Hounsfield Units in DICOM / MetaImage)
LUNG_WINDOW_LEVEL = -600.0
LUNG_WINDOW_WIDTH = 1500.0
IMAGE_TARGET_SIZE = 512

# Faster R-CNN Training & Inference Defaults
TRAINING_CONFIG = {
    "seed": 42,
    "epochs": 18,
    "batch_size": 4,
    "learning_rate": 0.0002,
    "weight_decay": 0.0005,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "trainable_backbone_layers": 3,
    "min_box_size_px": 4,
    "box_pad_px": 2,
    "eval_iou_threshold": 0.50,
    "eval_score_threshold": 0.50,
}

INFERENCE_CONFIG = {
    "default_confidence_threshold": 0.50,
    "min_confidence_threshold": 0.10,
    "max_confidence_threshold": 0.95,
    "nms_iou_threshold": 0.35,
    "max_detections": 20,
}

# Optional remote checkpoint URL for cloud deployment when trained_model.pth is hosted externally
REMOTE_MODEL_URL_ENV = "LUNGSCAN_MODEL_URL"
REMOTE_HF_REPO_ENV = "LUNGSCAN_HF_REPO"
REMOTE_HF_FILENAME_ENV = "LUNGSCAN_HF_FILENAME"
