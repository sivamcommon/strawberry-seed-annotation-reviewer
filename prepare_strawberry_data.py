"""
prepare_strawberry_data.py

Populates Data_In/{good, dry_bruise, wet_bruise}/ with padded seed crops from
a COCO directory (e.g., datasets_cv/condition_a/clean_pool or coco/fold_0/valid)
so you can immediately run `python main.py` to inspect and relabel seeds.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image

from config import DATA_DIR, REPO_ROOT, SEED_META_PATH


def crop_with_padding(pil_img, xyxy, pad_ratio=0.15, min_size=4):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    cx1 = max(0, int(round(x1 - w * pad_ratio)))
    cy1 = max(0, int(round(y1 - h * pad_ratio)))
    cx2 = min(pil_img.width, int(round(x2 + w * pad_ratio)))
    cy2 = min(pil_img.height, int(round(y2 + h * pad_ratio)))
    if (cx2 - cx1) < min_size or (cy2 - cy1) < min_size:
        return None
    return pil_img.crop((cx1, cy1, cx2, cy2))


def main():
    default_coco = Path(REPO_ROOT) / "datasets_cv" / "condition_a" / "clean_pool"

    parser = argparse.ArgumentParser(description="Populate Data_In/ with strawberry seed crops.")
    parser.add_argument("--coco-dir", default=str(default_coco), help="Folder containing _annotations.coco.json")
    parser.add_argument("--images-subdir", default="images", help="Subfolder for images ('images' for clean_pool, '.' for fold_k/valid)")
    parser.add_argument("--pad-ratio", type=float, default=0.15)
    parser.add_argument("--classes", nargs="+", default=["good", "dry_bruise", "wet_bruise"])
    args = parser.parse_args()

    coco_dir = Path(args.coco_dir)
    ann_path = coco_dir / "_annotations.coco.json"
    img_dir = coco_dir if args.images_subdir == "." else (coco_dir / args.images_subdir)

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    out_dir = Path(DATA_DIR)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for c in args.classes:
        (out_dir / c).mkdir(parents=True, exist_ok=True)

    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    keep = set(args.classes)
    counts = Counter()
    seed_meta = {}
    for im_info in coco["images"]:
        pil_img = Image.open(img_dir / im_info["file_name"]).convert("RGB")
        stem = Path(im_info["file_name"]).stem
        for idx, ann in enumerate(anns_by_img.get(im_info["id"], []), start=1):
            cname = cat_map[ann["category_id"]]
            if cname not in keep:
                continue
            bx, by, bw, bh = ann["bbox"]
            crop = crop_with_padding(pil_img, (bx, by, bx + bw, by + bh), pad_ratio=args.pad_ratio)
            if crop is None:
                continue
            out_name = f"{stem}_s{idx:03d}.jpg"
            crop.save(out_dir / cname / out_name, quality=95)
            seed_meta[out_name] = {
                "source_file": im_info["file_name"],
                "source_stem": stem,
                "seed_bbox": [bx, by, bw, bh],
                "label": cname,
            }
            counts[cname] += 1

    with open(SEED_META_PATH, "w", encoding="utf-8") as f:
        json.dump(seed_meta, f, indent=2)

    print(f"Populated {out_dir}: {dict(counts)} (total={sum(counts.values())})")
    print(f"Saved seed metadata to {SEED_META_PATH}")


if __name__ == "__main__":
    main()
