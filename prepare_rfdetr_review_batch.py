"""
prepare_rfdetr_review_batch.py

Standalone helper for preparing a Roboflow-exported region-annotated strawberry
dataset for the Confusion Matrix Reviewer App using RF-DETR-S (conf=0.10):
  1. Runs RF-DETR-S (class-agnostic NMS IoU=0.50) to localize seeds and record
     `predicted_label` directly from 1-stage RF-DETR-S.
  2. Assigns initial `true_label` geometrically (IoA >= 0.50) against manual
     region boxes (dry_bruise, wet_bruise, flat -> flat_seed, else good).
  3. Saves source images + COCO JSON to --pool-dir, crops seeds (pad=0.15) into
     Data_In/<true_label>/, and writes seed_metadata.json + dataset.csv.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rfdetr
import supervision as sv
import yaml
from PIL import Image

RFDETR_CLASSES = ["dry_bruise", "flat_seed", "good", "wet_bruise"]
POOL_CLASSES = ["good", "dry_bruise", "wet_bruise", "flat_seed"]
POOL_CLS_TO_ID = {c: i for i, c in enumerate(POOL_CLASSES)}


def compute_ioa(seed_xyxy, region_xyxy):
    sx1, sy1, sx2, sy2 = seed_xyxy
    rx1, ry1, rx2, ry2 = region_xyxy
    ix1, iy1 = max(sx1, rx1), max(sy1, ry1)
    ix2, iy2 = min(sx2, rx2), min(sy2, ry2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    seed_area = max(1e-6, (sx2 - sx1) * (sy2 - sy1))
    return inter / seed_area


def crop_with_padding(pil_img, xyxy, pad_ratio=0.15):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    cx1 = max(0, int(round(x1 - w * pad_ratio)))
    cy1 = max(0, int(round(y1 - h * pad_ratio)))
    cx2 = min(pil_img.width, int(round(x2 + w * pad_ratio)))
    cy2 = min(pil_img.height, int(round(y2 + h * pad_ratio)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return pil_img.crop((cx1, cy1, cx2, cy2))


def load_region_boxes(lbl_path: Path, names, img_w: int, img_h: int):
    boxes = []
    if not lbl_path.exists():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ps = ln.strip().split()
        if not ps:
            continue
        raw_name = names[int(ps[0])]
        norm_name = "flat_seed" if raw_name in ("flat", "flat_seed", "flat_region") else raw_name.replace("_region", "")
        cx, cy, bw, bh = map(float, ps[1:5])
        x1 = max(0.0, (cx - bw / 2.0) * img_w)
        y1 = max(0.0, (cy - bh / 2.0) * img_h)
        x2 = min(float(img_w), (cx + bw / 2.0) * img_w)
        y2 = min(float(img_h), (cy + bh / 2.0) * img_h)
        boxes.append({"class_name": norm_name, "xyxy": [x1, y1, x2, y2]})
    return boxes


def assign_geo_label(seed_xyxy, region_boxes, ioa_thresh=0.50):
    best_lbl = "good"
    best_ioa = ioa_thresh
    for rb in region_boxes:
        ioa = compute_ioa(seed_xyxy, rb["xyxy"])
        if ioa >= best_ioa:
            best_ioa = ioa
            best_lbl = rb["class_name"]
    return best_lbl


def main():
    app_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Prepare a region-annotated dataset with RF-DETR-S for review.")
    parser.add_argument("--yolo-dir", required=True, help="Path to YOLOv8 region-annotated dataset")
    parser.add_argument("--weights", default=str(app_dir / "models" / "rf_detector" / "rf-detr-s_weights.pt"))
    parser.add_argument("--pool-dir", default=str(app_dir / "source_pool"))
    parser.add_argument("--app-dir", default=str(app_dir))
    parser.add_argument("--split-tag", default="batch_rfdetr")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--ioa-thresh", type=float, default=0.50)
    parser.add_argument("--pad-ratio", type=float, default=0.15)
    args = parser.parse_args()

    yolo_dir = Path(args.yolo_dir)
    pool_dir = Path(args.pool_dir)
    pool_imgs = pool_dir / "images"
    target_app = Path(args.app_dir)
    data_in = target_app / "Data_In"

    for d in (pool_dir, data_in):
        if d.exists():
            shutil.rmtree(d)
    pool_imgs.mkdir(parents=True, exist_ok=True)
    for c in POOL_CLASSES:
        (data_in / c).mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((yolo_dir / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    rf_model = rfdetr.RFDETRSmall(pretrain_weights=args.weights, num_classes=4)

    seen_stems = {}
    for sp in ("train", "valid", "test"):
        img_sub = yolo_dir / sp / "images"
        lbl_sub = yolo_dir / sp / "labels"
        if not img_sub.exists():
            continue
        for ip in sorted(img_sub.glob("*.*")):
            stem = ip.stem.split("_jpg")[0]
            if stem not in seen_stems:
                seen_stems[stem] = (ip, lbl_sub / f"{ip.stem}.txt")

    coco_images, coco_annotations = [], []
    seed_meta = {}
    csv_rows = []
    ann_id = 1
    true_counts, pred_counts = Counter(), Counter()

    for img_id, stem in enumerate(sorted(seen_stems.keys()), start=1):
        ip, lp = seen_stems[stem]
        pil_img = Image.open(ip).convert("RGB")
        W, H = pil_img.size
        clean_file = f"{stem}.jpg"
        pil_img.save(pool_imgs / clean_file, quality=95)

        coco_images.append({"id": img_id, "file_name": clean_file, "width": W, "height": H})
        region_boxes = load_region_boxes(lp, names, W, H)

        d_rf = rf_model.predict(pil_img, threshold=args.conf)
        if len(d_rf) == 0:
            continue
        d_rf = sv.Detections(
            xyxy=d_rf.xyxy.astype(np.float32),
            confidence=d_rf.confidence.astype(np.float32),
            class_id=(d_rf.class_id.astype(int) - 1),
        ).with_nms(threshold=args.nms_iou, class_agnostic=True)

        order = sorted(range(len(d_rf)), key=lambda i: (round(float(d_rf.xyxy[i, 1]) / 20), float(d_rf.xyxy[i, 0])))
        for s_idx, k in enumerate(order, start=1):
            x1, y1, x2, y2 = [float(v) for v in d_rf.xyxy[k]]
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            rf_cls = RFDETR_CLASSES[int(d_rf.class_id[k])]
            rf_conf = float(d_rf.confidence[k])

            geo_lbl = assign_geo_label((x1, y1, x2, y2), region_boxes, ioa_thresh=args.ioa_thresh)
            crop = crop_with_padding(pil_img, (x1, y1, x2, y2), pad_ratio=args.pad_ratio)
            if crop is None:
                continue

            fname = f"{stem}_s{s_idx:03d}.jpg"
            dest_path = data_in / geo_lbl / fname
            crop.save(dest_path, quality=95)

            coco_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": POOL_CLS_TO_ID[geo_lbl],
                "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "iscrowd": 0,
            })
            ann_id += 1

            seed_meta[fname] = {
                "source_file": clean_file,
                "source_stem": stem,
                "seed_bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                "label": geo_lbl,
                "rfdetr_pred": rf_cls,
                "rfdetr_conf": round(rf_conf, 4),
            }
            csv_rows.append({
                "filename": fname,
                "file_path": str(dest_path),
                "true_label": geo_lbl,
                "updated_true_label": geo_lbl,
                "predicted_label": rf_cls,
                "split": args.split_tag,
            })
            true_counts[geo_lbl] += 1
            pred_counts[rf_cls] += 1

    coco_dict = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": i, "name": c, "supercategory": "seed"} for i, c in enumerate(POOL_CLASSES)],
    }
    (pool_dir / "_annotations.coco.json").write_text(json.dumps(coco_dict, indent=2), encoding="utf-8")
    (target_app / "seed_metadata.json").write_text(json.dumps(seed_meta, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(target_app / "dataset.csv", index=False)

    print(f"Prepared {len(coco_images)} strawberries -> {len(csv_rows)} seeds")
    print("Initial Geometric True Counts:", dict(true_counts))
    print("RF-DETR-S (10%) Pred Counts  :", dict(pred_counts))


if __name__ == "__main__":
    main()
