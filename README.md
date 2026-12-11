# Strawberry Seed Annotation Reviewer (`rfdetr-reviewer` branch)

A confusion matrix-based image reclassification inspector and label corrector tailored for **strawberry seed-level bruise curation** (`good`, `dry_bruise`, `wet_bruise`, `flat_seed`, plus annotation removal).

> **Attribution:** This application was modified from **Pirgash's previous Confusion Matrix-Based Image Classification Inspector and Label Corrector** app, extending it with strawberry-specific context visualization, multi-round label auditing, dynamic seed-crop rendering, and model-assisted prediction workflows.

---

## Branches in This Repository

* **`main`** — Uses the 2-stage **`ConvNeXt-V2-Femto`** 4-class crop classifier (included under `models/convnext_v2_femto_1x/`) with dynamic crop scaling.
* **`rfdetr-reviewer` (this branch)** — Uses **1-stage `RF-DETR-S` (`conf = 10%`, class-agnostic NMS `IoU = 0.50`)** both to localize seed bounding boxes on new region-annotated strawberry batches and to generate initial seed class predictions (`predicted_label`), alongside full support for raw region labels (`dry_bruise`, `wet_bruise`, `flat`) in the Source Strawberry Context viewer and dynamic Split Filtering.

---

## Key Modifications & Features

* **1-Stage `RF-DETR-S` Batch Preparation (`prepare_rfdetr_review_batch.py`) & Refresh (`src/data_loader.py`):**
  * Runs `RF-DETR-S` (`conf = 10%`, class-agnostic NMS `IoU = 0.50`) on cropped strawberry datasets (`train/valid/test` YOLOv8 region format) to detect seeds and populate `predicted_label`.
  * Assigns initial `true_label` geometrically (`IoA >= 0.50`) against manual region boxes (`dry_bruise`, `wet_bruise`, `flat` → `flat_seed`, else `good`).
  * Supports `update_predictions_with_rfdetr()` via `python main.py --refresh-preds` (with `ConvNeXt-V2-Femto` and `YOLO` fallbacks), preserving all manual edits.
* **Interactive Confusion Matrix Triage (`src/confusion_matrix_ui.py`):**
  * Builds the confusion matrix from `updated_true_label` vs. `predicted_label` (`RF-DETR-S 10%`), excluding removed seeds.
  * Automatically adapts the **Split Filter** (`Validation` / `Train` / `All Active`, or `All Active` for single-batch datasets).
* **Live-Synced Source Strawberry Context Viewer (`src/source_viewer.py`):**
  * Overlays all detected seed boxes (`good`, `dry_bruise`, `wet_bruise`, `flat_seed`), manual region boxes (`dry_bruise`, `wet_bruise`, `flat` with or without `_region` suffix), and highlights the active seed as **`CURRENT SEED`**.
* **Expanded Seed Taxonomy, Auditing & Portability (`config.py`, `main.py`, `src/image_visualization_ui.py`):**
  * Supports **`good`**, **`dry_bruise`**, **`wet_bruise`**, **`flat_seed`**, and **`Remove Annotation` (`__REMOVED__`)**.
  * **`View Changed Labels`** table with double-click jump to viewer + source preview, one-click revert, and `reconcile_csv_paths()` on startup.

---

## Project Structure

```text
.
├── config.py                     # Class definitions, paths, RF-DETR & ConvNeXt config
├── main.py                       # Entry point (--reset, --refresh-preds)
├── prepare_rfdetr_review_batch.py # Prepare new region-annotated batches using RF-DETR-S (10%)
├── prepare_strawberry_data.py    # Legacy prep helper
├── models/
│   ├── convnext_v2_femto_1x/     # Included ConvNeXt-V2-Femto fallback weights
│   └── rf_detector/              # Place rf-detr-s_weights.pt here (127 MB, excluded from git)
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── confusion_matrix_ui.py    # Interactive matrix, Split Filter, Changed Labels, Data_Out export
    ├── data_loader.py            # RF-DETR-S / ConvNeXt / YOLO prediction runners & dynamic cropper
    ├── image_visualization_ui.py # Seed crop viewer, thumbnail gallery, and relabeling controls
    └── source_viewer.py          # Source Strawberry Context viewer with CURRENT SEED highlight
```

---

## Getting Started (`rfdetr-reviewer` Branch)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place `RF-DETR-S` Weights
Because `rf-detr-s_weights.pt` (`~127 MB`) exceeds GitHub's `100 MB` file limit, place your trained checkpoint at:
```text
models/rf_detector/rf-detr-s_weights.pt
```
*(Or point `RFDETR_WEIGHTS_PATH` in `config.py` to your local checkpoint.)*

### 3. Prepare a Batch & Launch the Reviewer
```bash
python prepare_rfdetr_review_batch.py --yolo-dir path/to/region_dataset.yolov8
python main.py
```

* `python main.py --refresh-preds` — Re-run `RF-DETR-S` (`conf = 10%`) / `ConvNeXt` predictions on `dataset.csv` while keeping all manual edits.
* `python main.py --reset` — Rebuild `dataset.csv` from `Data_In/` and regenerate predictions.
