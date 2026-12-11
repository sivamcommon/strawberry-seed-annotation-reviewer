import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import yaml
from PIL import Image, ImageDraw, ImageFont, ImageTk

from config import ROBOFLOW_YOLO_DIR, SEED_META_PATH, SOURCE_COCO_DIR

SEED_COLORS = {
    "good": (80, 220, 100),
    "dry_bruise": (255, 165, 0),
    "wet_bruise": (255, 60, 90),
    "flat_seed": (180, 130, 255),
}
REGION_COLORS = {
    "dry_bruise_region": (255, 215, 0),
    "wet_bruise_region": (0, 210, 255),
    "flat_region": (200, 140, 255),
}


def _load_seed_meta():
    if os.path.exists(SEED_META_PATH):
        with open(SEED_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _load_source_coco_index():
    ann_path = os.path.join(SOURCE_COCO_DIR, "_annotations.coco.json")
    if not os.path.exists(ann_path):
        return {}, {}
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)
    by_file = {}
    for im in coco["images"]:
        by_file[im["file_name"]] = (im, anns_by_img.get(im["id"], []), cat_map)
    return by_file, cat_map


def _load_region_boxes_for_stem(stem, img_w, img_h):
    """Read dry_bruise_region / wet_bruise_region boxes from Roboflow YOLOv8 labels."""
    yaml_path = os.path.join(ROBOFLOW_YOLO_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        return []
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]

    regions = []
    for sp in ("train", "valid", "test"):
        lbl_dir = Path(ROBOFLOW_YOLO_DIR) / sp / "labels"
        if not lbl_dir.exists():
            continue
        matches = list(lbl_dir.glob(f"{stem}_jpg.rf.*.txt")) + list(lbl_dir.glob(f"{stem}.txt"))
        if not matches:
            continue
        for line in matches[0].read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            cname = names[int(parts[0])]
            if cname.endswith("_region"):
                rlabel = cname
            elif cname in ("dry_bruise", "wet_bruise", "flat"):
                rlabel = f"{cname}_region"
            else:
                continue
            cx, cy, w, h = [float(v) for v in parts[1:5]]
            x1 = (cx - w / 2.0) * img_w
            y1 = (cy - h / 2.0) * img_h
            x2 = (cx + w / 2.0) * img_w
            y2 = (cy + h / 2.0) * img_h
            regions.append((rlabel, [x1, y1, x2, y2]))
        break
    return regions


def render_source_strawberry(seed_filename, show_annotations=True):
    """Return (annotated_pil_img, source_filename, seed_count) or (None, error_msg, 0)."""
    meta = _load_seed_meta()
    entry = meta.get(seed_filename)
    if entry:
        source_file = entry["source_file"]
        source_stem = entry["source_stem"]
        highlight_bbox = entry.get("seed_bbox")
    else:
        stem_part = Path(seed_filename).stem
        source_stem = stem_part.rsplit("_s", 1)[0] if "_s" in stem_part else stem_part
        source_file = f"{source_stem}.jpg"
        highlight_bbox = None

    img_path = os.path.join(SOURCE_COCO_DIR, "images", source_file)
    if not os.path.exists(img_path):
        return None, f"Source image not found:\n{img_path}", 0

    pil_img = Image.open(img_path).convert("RGB")
    by_file, _ = _load_source_coco_index()
    _, seed_anns, cat_map = by_file.get(source_file, (None, [], {}))

    if not show_annotations:
        return pil_img, source_file, len(seed_anns)

    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    for rname, (rx1, ry1, rx2, ry2) in _load_region_boxes_for_stem(source_stem, pil_img.width, pil_img.height):
        col = REGION_COLORS.get(rname, (255, 255, 255))
        draw.rectangle([rx1, ry1, rx2, ry2], outline=col, width=3)
        draw.text((rx1 + 3, max(0, ry1 - 16)), rname, fill=col, font=font)

    for ann in seed_anns:
        bx, by, bw, bh = ann["bbox"]
        cname = cat_map[ann["category_id"]]
        col = SEED_COLORS.get(cname, (200, 200, 200))
        draw.rectangle([bx, by, bx + bw, by + bh], outline=col, width=2)

    if highlight_bbox is not None:
        hx, hy, hw, hh = highlight_bbox
        draw.rectangle([hx - 4, hy - 4, hx + hw + 4, hy + hh + 4], outline=(255, 255, 255), width=3)
        draw.rectangle([hx - 1, hy - 1, hx + hw + 1, hy + hh + 1], outline=(255, 0, 255), width=2)
        tag = "CURRENT SEED"
        tb = draw.textbbox((hx, max(0, hy - 18)), tag, font=font)
        draw.rectangle([tb[0] - 2, tb[1] - 1, tb[2] + 2, tb[3] + 1], fill=(0, 0, 0))
        draw.text((hx, max(0, hy - 18)), tag, fill=(255, 255, 0), font=font)

    return pil_img, source_file, len(seed_anns)


class SourceStrawberryViewer:
    """Reusable Toplevel viewer that updates automatically when navigating seeds."""

    def __init__(self, parent=None):
        self.parent = parent
        self.win = None
        self.current_seed = None
        self.show_ann_var = None
        self.header_var = None
        self.img_label = None
        self._tk_img = None

    def is_open(self):
        if self.win is None:
            return False
        try:
            return bool(self.win.winfo_exists())
        except tk.TclError:
            self.win = None
            return False

    def open_or_update(self, seed_filename):
        self.current_seed = seed_filename
        if self.is_open():
            self._refresh()
            self.win.lift()
            return

        img, info, _ = render_source_strawberry(seed_filename, show_annotations=True)
        if img is None:
            messagebox.showerror("Source Image Not Found", info)
            return

        self.win = tk.Toplevel(self.parent)
        self.win.geometry("920x780")

        top_bar = ttk.Frame(self.win)
        top_bar.pack(fill="x", padx=12, pady=8)

        self.show_ann_var = tk.BooleanVar(master=self.win, value=True)
        self.header_var = tk.StringVar(master=self.win, value="")
        ttk.Label(top_bar, textvariable=self.header_var, font=("Arial", 11, "bold")).pack(side="left")
        ttk.Checkbutton(
            top_bar,
            text="Show Seed & Region Annotations",
            variable=self.show_ann_var,
            command=self._refresh,
        ).pack(side="right")

        legend = "Legend: Green=good | Orange=dry_bruise | Red=wet_bruise | Gold/Cyan=regions | Magenta=CURRENT"
        ttk.Label(self.win, text=legend, font=("Arial", 9)).pack(anchor="w", padx=12)

        self.img_label = tk.Label(self.win, borderwidth=2, relief="solid")
        self.img_label.pack(expand=True, padx=12, pady=8)

        self._refresh()

    def update_if_open(self, seed_filename):
        if self.is_open():
            self.current_seed = seed_filename
            self._refresh()

    def _refresh(self):
        if not self.is_open() or not self.current_seed:
            return
        rendered, info, _ = render_source_strawberry(self.current_seed, show_annotations=self.show_ann_var.get())
        if rendered is None:
            self.header_var.set(f"Missing source for {self.current_seed}")
            return
        self.win.title(f"Source Strawberry Context — {info} ({self.current_seed})")
        self.header_var.set(f"Source: {info}   |   Seed: {self.current_seed}")
        max_w, max_h = 860, 660
        scale = min(max_w / rendered.width, max_h / rendered.height, 1.5)
        nw, nh = max(1, int(rendered.width * scale)), max(1, int(rendered.height * scale))
        disp = rendered.resize((nw, nh), Image.Resampling.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(disp, master=self.win)
        self.img_label.config(image=self._tk_img)
        self.img_label.image = self._tk_img
        self.win.update_idletasks()


def show_source_strawberry_window(seed_filename):
    viewer = SourceStrawberryViewer()
    viewer.open_or_update(seed_filename)
    return viewer
