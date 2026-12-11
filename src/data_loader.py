import json
import os
import shutil
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

from config import (
    CLEANED_POOL_IMG_DIR,
    CONVNEXT_RUN_DIR,
    CSV_PATH,
    DATA_DIR,
    Model_Path,
    REMOVED_LABEL,
    REVIEW_PAD_RATIO,
    RFDETR_CONF,
    RFDETR_WEIGHTS_PATH,
    SEED_META_PATH,
    SPLITS_MANIFEST_PATH,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_SEED_META_CACHE = None
_SOURCE_IMG_CACHE = {}


def load_seed_meta():
    global _SEED_META_CACHE
    if _SEED_META_CACHE is None:
        if os.path.exists(SEED_META_PATH):
            with open(SEED_META_PATH, "r", encoding="utf-8") as f:
                _SEED_META_CACHE = json.load(f)
        else:
            _SEED_META_CACHE = {}
    return _SEED_META_CACHE


def crop_seed_from_source(seed_filename, fallback_path=None, pad_ratio=REVIEW_PAD_RATIO):
    """Crop the seed dynamically from clean_pool/images/ using normalized seed_bbox."""
    if "split" in df.columns and df["split"].notna().all():
        return df
    meta = load_seed_meta()
    entry = meta.get(seed_filename)
    if entry:
        src_path = os.path.join(CLEANED_POOL_IMG_DIR, entry["source_file"])
        if os.path.exists(src_path):
            if src_path not in _SOURCE_IMG_CACHE:
                _SOURCE_IMG_CACHE[src_path] = Image.open(src_path).convert("RGB")
            pil_img = _SOURCE_IMG_CACHE[src_path]
            bx, by, bw, bh = entry["seed_bbox"]
            cx1 = max(0, int(round(bx - bw * pad_ratio)))
            cy1 = max(0, int(round(by - bh * pad_ratio)))
            cx2 = min(pil_img.width, int(round(bx + bw + bw * pad_ratio)))
            cy2 = min(pil_img.height, int(round(by + bh + bh * pad_ratio)))
            if cx2 > cx1 and cy2 > cy1:
                return pil_img.crop((cx1, cy1, cx2, cy2))

    if fallback_path and os.path.exists(fallback_path):
        return Image.open(fallback_path).convert("RGB")
    return None


def _get_val_stems():
    if not os.path.exists(SPLITS_MANIFEST_PATH):
        return set()
    with open(SPLITS_MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    stems = set()
    for g in manifest.get("single_80_20", {}).get("val_groups", []):
        if g == "group_145204_145514":
            stems.update(["20261124_145204", "20261124_145514"])
        else:
            stems.add(g)
    return stems


def annotate_splits(df):
    """Attach train/val/removed split labels to df without altering any label edits."""
    if "split" in df.columns and df["split"].notna().all():
        return df
    meta = load_seed_meta()
    val_stems = _get_val_stems()
    splits = []
    for _, row in df.iterrows():
        if row.get("updated_true_label") == REMOVED_LABEL:
            splits.append("removed")
            continue
        fname = str(row["filename"])
        stem = meta[fname]["source_stem"] if fname in meta else fname.rsplit("_s", 1)[0]
        splits.append("val" if stem in val_stems else "train")
    df["split"] = splits
    return df


def create_initial_csv():
    data = []
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Input directory not found: {DATA_DIR}")

    for category in sorted(os.listdir(DATA_DIR)):
        category_path = os.path.join(DATA_DIR, category)
        if not os.path.isdir(category_path):
            continue
        for image in sorted(os.listdir(category_path)):
            if os.path.splitext(image)[1].lower() not in IMAGE_EXTS:
                continue
            image_path = os.path.join(category_path, image)
            data.append([image, image_path, category, category])

    df = pd.DataFrame(data, columns=["filename", "file_path", "true_label", "updated_true_label"])
    df.to_csv(CSV_PATH, index=False)
    print(f"Initial CSV file created ({len(df)} images) at {CSV_PATH}")


def update_predictions_with_convnext(use_tta=False):
    """Refresh predicted_label and split using ConvNeXt-V2-Femto 1.3x while preserving edits."""
    df = pd.read_csv(CSV_PATH)
    if df.empty:
        df["predicted_label"] = []
        df["split"] = []
        df.to_csv(CSV_PATH, index=False)
        return

    bak = CSV_PATH + ".bak_pre_convnext130"
    if not os.path.exists(bak):
        shutil.copy2(CSV_PATH, bak)

    df = annotate_splits(df)
    prep_path = os.path.join(CONVNEXT_RUN_DIR, "preprocess.json")
    ckpt_path = os.path.join(CONVNEXT_RUN_DIR, "model.pt")
    with open(prep_path, "r", encoding="utf-8") as f:
        prep = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    net = timm.create_model(ckpt["model_info"]["timm_id"], pretrained=False, num_classes=len(classes))
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    h, w = prep["input_height"], prep["input_width"]
    mean = np.array(prep["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.array(prep["std"], dtype=np.float32).reshape(1, 1, 3)

    tensors, active_indices = [], []
    preds = [REMOVED_LABEL if r.get("updated_true_label") == REMOVED_LABEL else "No Prediction" for _, r in df.iterrows()]

    for idx, row in df.iterrows():
        if row.get("updated_true_label") == REMOVED_LABEL:
            continue
        crop = crop_seed_from_source(str(row["filename"]), fallback_path=str(row["file_path"]))
        if crop is None:
            continue
        im = ImageOps.exif_transpose(crop).convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
        arr = (np.asarray(im, dtype=np.float32) / 255.0 - mean) / std
        tensors.append(arr.transpose(2, 0, 1))
        active_indices.append(idx)

    if tensors:
        x = torch.from_numpy(np.stack(tensors)).to(device)
        with torch.no_grad():
            for i in range(0, len(x), 64):
                xb = x[i : i + 64]
                logits = (net(xb) + net(torch.flip(xb, [3]))) / 2.0 if use_tta else net(xb)
                batch_preds = logits.argmax(dim=1).cpu().tolist()
                for row_idx, cls_idx in zip(active_indices[i : i + 64], batch_preds):
                    preds[row_idx] = classes[cls_idx]

    df["predicted_label"] = preds
    df.to_csv(CSV_PATH, index=False)
    print(f"Updated ConvNeXt-1.3x predictions ({len(active_indices)} active seeds) at {CSV_PATH}")


def update_predictions_with_rfdetr():
    """Refresh predicted_label using 1-stage RF-DETR-S matched to seed_bbox, preserving edits."""
    import rfdetr
    import supervision as sv

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        return
    bak = CSV_PATH + ".bak_pre_rfdetr"
    if not os.path.exists(bak):
        shutil.copy2(CSV_PATH, bak)

    meta = load_seed_meta()
    model = rfdetr.RFDETRSmall(pretrain_weights=RFDETR_WEIGHTS_PATH, num_classes=4)
    classes = ["dry_bruise", "flat_seed", "good", "wet_bruise"]
    dets_by_src = {}
    preds = []

    for _, row in df.iterrows():
        if row.get("updated_true_label") == REMOVED_LABEL:
            preds.append(REMOVED_LABEL)
            continue
        fname = str(row["filename"])
        entry = meta.get(fname)
        if not entry:
            preds.append(row.get("predicted_label", "No Prediction"))
            continue
        src_file = entry["source_file"]
        src_path = os.path.join(CLEANED_POOL_IMG_DIR, src_file)
        if src_file not in dets_by_src and os.path.exists(src_path):
            d = model.predict(Image.open(src_path).convert("RGB"), threshold=RFDETR_CONF)
            if len(d):
                dets_by_src[src_file] = sv.Detections(
                    xyxy=d.xyxy.astype(np.float32),
                    confidence=d.confidence.astype(np.float32),
                    class_id=(d.class_id.astype(int) - 1),
                ).with_nms(threshold=0.50, class_agnostic=True)
            else:
                dets_by_src[src_file] = sv.Detections.empty()

        d_src = dets_by_src.get(src_file, sv.Detections.empty())
        if len(d_src) == 0:
            preds.append("No Prediction")
            continue
        bx, by, bw, bh = entry["seed_bbox"]
        gt_box = np.array([[bx, by, bx + bw, by + bh]], dtype=np.float32)
        ious = sv.box_iou_batch(gt_box, d_src.xyxy)[0]
        best_i = int(ious.argmax())
        preds.append(classes[int(d_src.class_id[best_i])] if ious[best_i] >= 0.30 else "No Prediction")

    df["predicted_label"] = preds
    df.to_csv(CSV_PATH, index=False)
    print(f"Updated RF-DETR-S (conf={RFDETR_CONF:.2f}) predictions at {CSV_PATH}")


def update_predictions_from_csv():
    if os.path.exists(RFDETR_WEIGHTS_PATH):
        update_predictions_with_rfdetr()
        return
    if os.path.exists(os.path.join(CONVNEXT_RUN_DIR, "model.pt")):
        update_predictions_with_convnext()
        return

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        df["predicted_label"] = []
        df.to_csv(CSV_PATH, index=False)
        print("CSV is empty; no predictions generated.")
        return

    model = YOLO(Model_Path)
    imgsz = 64
    if hasattr(model, "model") and hasattr(model.model, "args") and isinstance(model.model.args, dict):
        imgsz = model.model.args.get("imgsz", 64)

    predicted_labels = []
    for _, row in df.iterrows():
        image_path = row["file_path"]
        results = model.predict(image_path, imgsz=imgsz, verbose=False)
        if results and results[0].probs is not None:
            predicted_label = results[0].names[int(results[0].probs.top1)]
        else:
            predicted_label = "No Prediction"
        predicted_labels.append(predicted_label)

    df["predicted_label"] = predicted_labels
    df.to_csv(CSV_PATH, index=False)
    print(f"Predictions updated ({len(df)} images) and saved at {CSV_PATH}")


if __name__ == "__main__":
    create_initial_csv()
    update_predictions_from_csv()
