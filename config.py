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
_CLEANED_POOL = os.path.join(REPO_ROOT, "datasets_cv", "condition_a_cleaned", "clean_pool")
SOURCE_COCO_DIR = _CLEANED_POOL if os.path.isdir(_CLEANED_POOL) else os.path.join(REPO_ROOT, "datasets_cv", "condition_a", "clean_pool")
CLEANED_POOL_IMG_DIR = os.path.join(SOURCE_COCO_DIR, "images")
ROBOFLOW_YOLO_DIR = os.path.join(REPO_ROOT, "dataset", "stw_seed_test_2_cleaned.yolov8")
SEED_META_PATH = os.path.join(BASE_DIR, "seed_metadata.json")
SPLITS_MANIFEST_PATH = os.path.join(REPO_ROOT, "datasets_cls", "data_out_cleaned", "splits_manifest.json")
_LOCAL_CONVNEXT = os.path.join(BASE_DIR, "models", "convnext_v2_femto_1x")
_REPO_CONVNEXT = os.path.join(
    REPO_ROOT,
    "2_model_pipeline",
    "results",
    "convnext-femto",
    "1x scale",
    "stw_seed_classification_with_ConvNeXt-V2-Femto",
)
CONVNEXT_RUN_DIR = _LOCAL_CONVNEXT if os.path.exists(os.path.join(_LOCAL_CONVNEXT, "model.pt")) else _REPO_CONVNEXT
REVIEW_PAD_RATIO = 0.150  # 1.0x crop size (1.30x normalized seed_bbox)
