# Strawberry Seed Annotation Reviewer

A confusion matrix-based image reclassification inspector and label corrector tailored for **strawberry seed-level bruise curation** (`good`, `dry_bruise`, `wet_bruise`, `flat_seed`, plus annotation removal).

> **Attribution:** This application was modified from **Pirgash's previous Confusion Matrix-Based Image Classification Inspector and Label Corrector** app, extending it with strawberry-specific context visualization, multi-round label auditing, model-assisted prediction refresh, and dynamic seed-crop rendering.

---

## Branches

* **`main` (this branch):** Uses the 2-stage **`ConvNeXt-V2-Femto`** 4-class crop classifier (included under `models/convnext_v2_femto_1x/`).
* **`rfdetr-reviewer`:** Uses **1-stage `RF-DETR-S` (`conf = 10%`, class-agnostic NMS `IoU = 0.50`)** to detect seeds directly on new region-annotated batches (`prepare_rfdetr_review_batch.py`) and pre-fill predictions in the reviewer.

---

## Key Modifications & Features

* **Interactive Confusion Matrix Triage (`src/confusion_matrix_ui.py`):**
  * Builds the confusion matrix from `updated_true_label` vs. `predicted_label` (excluding removed seeds).
  * Includes a **Split Filter** (`Validation`, `Train`, `All Active`) to separate unseen validation errors from training-set label-noise candidates.
  * Automatically refreshes the matrix and change counter whenever labels are updated.
* **Live-Synced Source Strawberry Context Viewer (`src/source_viewer.py`):**
  * Opens the full cropped strawberry image alongside the seed crop, overlaying all seed boxes, `dry_bruise_region` / `wet_bruise_region` boxes, and highlighting the active seed as **`CURRENT SEED`**.
  * Automatically updates as you navigate (`<` / `>`, arrow keys, or bottom thumbnails) and supports toggling annotation overlays.
* **Expanded Seed Taxonomy & Removal (`config.py`, `src/image_visualization_ui.py`):**
  * Supports **`good`**, **`dry_bruise`**, **`wet_bruise`**, **`flat_seed`**, and **`Remove Annotation` (`__REMOVED__`)** (logged to `Data_Out/removed_annotations.csv`).
  * Renders `ENLARGE_TARGET_SIZE = 380` Lanczos-upscaled seed crops with a 15-thumbnail windowed gallery to prevent Windows GDI overflow.
* **ConvNeXt-V2-Femto Inference & Dynamic Cropping (`src/data_loader.py`):**
  * Supports `ConvNeXt-V2-Femto` (`model.pt` + `preprocess.json`) with dynamic cropping from source strawberry images (`crop_seed_from_source()`), with YOLO (`best.pt`) fallback.
  * Preserves all manual edits when refreshing predictions (`python main.py --refresh-preds`).
* **Change Auditing & Path Reconciliation (`main.py`, `src/confusion_matrix_ui.py`):**
  * **`View Changed Labels`** table with double-click jump to the viewer (auto-opening the source strawberry preview) and one-click **Revert Selected to Original**.
  * `reconcile_csv_paths()` automatically repairs stale file paths if the workspace folder is moved.

---

## Project Structure

```text
.
├── config.py                     # Class definitions, paths, and review crop settings
├── main.py                       # Entry point (--reset, --refresh-preds)
├── models/
│   └── convnext_v2_femto_1x/     # Included ConvNeXt-V2-Femto classifier (model.pt + preprocess.json)
├── prepare_strawberry_data.py    # Helper to prepare Data_In/ and seed_metadata.json
├── requirements.txt              # Python dependencies
├── README.md
└── src/
    ├── __init__.py
    ├── confusion_matrix_ui.py    # Interactive matrix, Split Filter, Changed Labels, Data_Out export
    ├── data_loader.py            # ConvNeXt / YOLO prediction runner & dynamic seed cropper
    ├── image_visualization_ui.py # Seed crop viewer, thumbnail gallery, and relabeling controls
    └── source_viewer.py          # Source Strawberry Context viewer with CURRENT SEED highlight
```

---

## Included Classification Model

This repository includes the trained **`ConvNeXt-V2-Femto`** 4-class strawberry seed classifier used for prediction-assisted review under `models/convnext_v2_femto_1x/`:

* **`model.pt`** (`~18.5 MB`, `4.85M` parameters, `timm` `ConvNeXt-V2-Femto` checkpoint)
* **`preprocess.json`** (`224×224` RGB bicubic resize, EXIF-corrected, ImageNet mean/std normalization)
* **Classes:** `dry_bruise`, `flat_seed`, `good`, `wet_bruise`

`config.py` automatically loads `models/convnext_v2_femto_1x/` out of the box (with fallback to `best.pt` YOLO if `ConvNeXt` weights are absent).

---

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data & Run
Place your seed dataset in `Data_In/<class>/` (or configure `SOURCE_COCO_DIR`, `SEED_META_PATH`, and `CONVNEXT_RUN_DIR` in `config.py`), then launch:

```bash
python main.py
```

* `python main.py --refresh-preds` — Re-run model predictions into `dataset.csv` while preserving all existing manual label edits.
* `python main.py --reset` — Rebuild `dataset.csv` from `Data_In/` and regenerate predictions.
