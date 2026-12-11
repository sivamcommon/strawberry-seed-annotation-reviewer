import os

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths
DATA_DIR = os.path.join(BASE_DIR, "Data_In")       # Input Data path (class subfolders)
CSV_PATH = os.path.join(BASE_DIR, "dataset.csv")   # Dataset csv file path
Data_Out_Path = os.path.join(BASE_DIR, "Data_Out") # DataOut path
Model_Path = os.path.join(BASE_DIR, "best.pt")     # Trained YOLO classifier weights

# Strawberry seed review classes (order preserved in relabel panel)
CLASS_LABELS = {
    "good": "Good Seed",
    "dry_bruise": "Dry Bruise",
    "wet_bruise": "Wet Bruise",
    "flat_seed": "Flat Seed",
    "no_seed": "Not a Seed / Remove",
}

# Target display size (longest side in px) for upscaling small seed crops
ENLARGE_TARGET_SIZE = 380

# Sentinel value stored in updated_true_label when a seed annotation is removed
REMOVED_LABEL = "__REMOVED__"


def _find_repo_root(start_dir):
    cur = os.path.abspath(start_dir)
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "datasets_cv")) or os.path.isdir(os.path.join(cur, "dataset")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(os.path.join(start_dir, "..", "..", "..", ".."))


REPO_ROOT = _find_repo_root(BASE_DIR)
_BATCH_12_11_POOL = os.path.join(REPO_ROOT, "datasets_cv", "stw_12_11_pool")
_CLEANED_POOL = os.path.join(REPO_ROOT, "datasets_cv", "condition_a_cleaned", "clean_pool")
SOURCE_COCO_DIR = _BATCH_12_11_POOL if os.path.isdir(_BATCH_12_11_POOL) else (
    _CLEANED_POOL if os.path.isdir(_CLEANED_POOL) else os.path.join(REPO_ROOT, "datasets_cv", "condition_a", "clean_pool")
)
CLEANED_POOL_IMG_DIR = os.path.join(SOURCE_COCO_DIR, "images")
_BATCH_12_11_YOLO = os.path.join(REPO_ROOT, "dataset", "stw_12_11.yolov8_cleaned_regions")
ROBOFLOW_YOLO_DIR = _BATCH_12_11_YOLO if os.path.isdir(_BATCH_12_11_YOLO) else os.path.join(REPO_ROOT, "dataset", "stw_seed_test_2_cleaned.yolov8")
SEED_META_PATH = os.path.join(BASE_DIR, "seed_metadata.json")
SPLITS_MANIFEST_PATH = os.path.join(REPO_ROOT, "datasets_cls", "data_out_cleaned", "splits_manifest.json")
_LOCAL_RFDETR = os.path.join(BASE_DIR, "models", "rf_detector", "rf-detr-s_weights.pt")
_REPO_RFDETR = os.path.join(REPO_ROOT, "models", "rf_detector", "rf-detr-s_weights.pt")
RFDETR_WEIGHTS_PATH = _LOCAL_RFDETR if os.path.exists(_LOCAL_RFDETR) else _REPO_RFDETR
RFDETR_CONF = 0.10
CONVNEXT_RUN_DIR = os.path.join(
    REPO_ROOT,
    "2_model_pipeline",
    "results",
    "convnext-femto",
    "1x scale",
    "stw_seed_classification_with_ConvNeXt-V2-Femto",
)
REVIEW_PAD_RATIO = 0.150  # 1.0x crop size (1.30x normalized seed_bbox)
