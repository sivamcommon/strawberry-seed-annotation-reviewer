import os
import tkinter as tk
from tkinter import Scrollbar, ttk
import pandas as pd
from PIL import Image, ImageTk

from config import CLASS_LABELS, CSV_PATH, ENLARGE_TARGET_SIZE, REMOVED_LABEL
from src.data_loader import crop_seed_from_source
from src.source_viewer import SourceStrawberryViewer


def show_image_visualization_window(
    true_label,
    predicted_label,
    df,
    filtered_override=None,
    title_override=None,
    on_change_callback=None,
    initial_filename=None,
    open_source_preview=False,
):
    if filtered_override is not None:
        filtered_df = filtered_override
    else:
        filtered_df = df[(df["true_label"] == true_label) & (df["predicted_label"] == predicted_label)]

    if filtered_df.empty:
        print(f"No images found for True={true_label}, Predicted={predicted_label}")
        return

    window = tk.Toplevel()
    window.title(title_override or f"Strawberry Seed Review: {true_label} predicted as {predicted_label}")
    window.geometry("1100x860")

    source_viewer = SourceStrawberryViewer(parent=window)
    window.source_viewer = source_viewer

    main_frame = ttk.Frame(window)
    main_frame.pack(fill="both", expand=True, padx=10, pady=10)

    row_1_frame = ttk.Frame(main_frame)
    row_1_frame.pack(fill="x", expand=False)

    left_frame_1 = ttk.Frame(row_1_frame, width=300, height=580, borderwidth=2, relief="solid")
    left_frame_1.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
    left_frame_1.grid_propagate(False)

    right_frame_1 = ttk.Frame(row_1_frame, width=540, height=580, borderwidth=2, relief="solid")
    right_frame_1.grid(row=0, column=1, sticky="nsew", padx=(10, 10))
    right_frame_1.grid_propagate(False)

    right_frame_2 = ttk.Frame(row_1_frame, width=220, height=580, borderwidth=2, relief="solid")
    right_frame_2.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
    right_frame_2.grid_propagate(False)

    row_2_frame = ttk.Frame(main_frame)
    row_2_frame.pack(fill="both", expand=False, pady=10)

    gallery_frame = ttk.Frame(row_2_frame, width=900, height=190, borderwidth=2, relief="solid")
    gallery_frame.pack(fill="x", expand=False)
    gallery_frame.grid_propagate(False)

    label_info_frame = ttk.Frame(left_frame_1)
    label_info_frame.pack(fill="both", expand=True, padx=12, pady=12)

    true_label_var = tk.StringVar(value="")
    pred_label_var = tk.StringVar(value="")
    updated_label_var = tk.StringVar(value="")
    status_badge_var = tk.StringVar(value="")
    feedback_var = tk.StringVar(value="")
    filename_var = tk.StringVar(value="")

    ttk.Label(label_info_frame, text="Original True Label", font=("Arial", 12), anchor="w").pack(fill="x", pady=2)
    ttk.Label(label_info_frame, textvariable=true_label_var, font=("Arial", 17, "bold"), foreground="green").pack(
        fill="x", pady=(0, 10)
    )

    ttk.Label(label_info_frame, text="Predicted Label", font=("Arial", 12), anchor="w").pack(fill="x", pady=2)
    ttk.Label(label_info_frame, textvariable=pred_label_var, font=("Arial", 17, "bold"), foreground="blue").pack(
        fill="x", pady=(0, 10)
    )

    ttk.Label(label_info_frame, text="Current Updated Label", font=("Arial", 12), anchor="w").pack(fill="x", pady=2)
    ttk.Label(label_info_frame, textvariable=updated_label_var, font=("Arial", 17, "bold"), foreground="red").pack(
        fill="x", pady=(0, 6)
    )

    status_badge_label = tk.Label(
        label_info_frame, textvariable=status_badge_var, font=("Arial", 10, "bold"), padx=8, pady=4, relief="ridge"
    )
    status_badge_label.pack(fill="x", pady=(2, 10))

    ttk.Label(label_info_frame, text="Seed File", font=("Arial", 11), anchor="w").pack(fill="x", pady=(4, 2))
    ttk.Label(label_info_frame, textvariable=filename_var, font=("Arial", 9), wraplength=260).pack(fill="x")

    tk.Button(
        label_info_frame,
        text="View Source Strawberry\n(+ Seed & Region Boxes)",
        font=("Arial", 10, "bold"),
        bg="#1f6feb",
        fg="white",
        pady=6,
        command=lambda: source_viewer.open_or_update(os.path.basename(img_paths[current_index])) if img_paths else None,
    ).pack(fill="x", pady=(14, 6))

    feedback_label = tk.Label(
        label_info_frame, textvariable=feedback_var, font=("Arial", 10, "bold"), fg="#0f5132", wraplength=260
    )
    feedback_label.pack(fill="x", pady=(6, 0))

    image_display_frame = ttk.Frame(right_frame_1)
    image_display_frame.pack(fill="both", expand=True)

    enlarged_label = tk.Label(image_display_frame, width=480, height=480, borderwidth=2, relief="solid")
    enlarged_label.pack(expand=True, pady=(10, 0))

    nav_frame = ttk.Frame(image_display_frame)
    nav_frame.pack(fill="x", pady=10)

    current_index = 0
    img_paths = []
    gallery_window_size = 15  # Keep <= 15 thumbnails rendered to avoid Windows GDI >32767px overflow
    window.img_refs = []

    def update_enlarged_image(img_path):
        fname = os.path.basename(img_path)
        img = crop_seed_from_source(fname, fallback_path=img_path)
        if img is None:
            img = Image.open(img_path)
        ow, oh = img.size
        scale = ENLARGE_TARGET_SIZE / max(ow, oh, 1)
        nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img, master=window)
        enlarged_label.config(image=img_tk)
        enlarged_label.image = img_tk
        window._enlarged_tk = img_tk
        split_tag = ""
        latest_df = pd.read_csv(CSV_PATH)
        r = latest_df.loc[latest_df["file_path"] == img_path]
        if not r.empty and "split" in r.columns:
            split_tag = f"  [{str(r['split'].values[0]).upper()}]"
        filename_var.set(f"{fname}{split_tag}")

    def render_gallery_window():
        for child in scroll_frame.winfo_children():
            child.destroy()
        window.img_refs.clear()
        if not img_paths:
            return

        half = gallery_window_size // 2
        start = max(0, current_index - half)
        end = min(len(img_paths), start + gallery_window_size)
        start = max(0, end - gallery_window_size)

        latest_df = pd.read_csv(CSV_PATH)
        changed_set = set(latest_df.loc[latest_df["updated_true_label"] != latest_df["true_label"], "file_path"])
        removed_set = set(latest_df.loc[latest_df["updated_true_label"] == REMOVED_LABEL, "file_path"])

        for col_idx, idx in enumerate(range(start, end)):
            p = img_paths[idx]
            thumb = crop_seed_from_source(os.path.basename(p), fallback_path=p)
            if thumb is None:
                thumb = Image.open(p)
            tw, th = thumb.size
            t_scale = 110 / max(tw, th, 1)
            thumb = thumb.resize((max(1, int(round(tw * t_scale))), max(1, int(round(th * t_scale)))), Image.Resampling.LANCZOS)
            thumb_tk = ImageTk.PhotoImage(thumb, master=window)
            window.img_refs.append(thumb_tk)

            if idx == current_index:
                hl_col, hl_thick = "red", 3
            elif p in removed_set:
                hl_col, hl_thick = "#fd7e14", 3
            elif p in changed_set:
                hl_col, hl_thick = "#2ea043", 3
            else:
                hl_col, hl_thick = "black", 1

            lbl = tk.Label(
                scroll_frame,
                image=thumb_tk,
                width=126,
                height=126,
                borderwidth=1,
                relief="solid",
                highlightbackground=hl_col,
                highlightthickness=hl_thick,
            )
            lbl.image = thumb_tk
            lbl.grid(row=0, column=col_idx, padx=4, pady=4)
            lbl.bind("<Button-1>", lambda _ev, i=idx: show_at_index(i))

        scroll_frame.update_idletasks()
        canvas.config(scrollregion=canvas.bbox("all"))
        canvas.xview_moveto(0)

    def update_position_label():
        position_var.set(f"{current_index + 1} / {len(img_paths)}")

    def update_nav_buttons():
        prev_button.config(state="normal" if current_index > 0 else "disabled")
        next_button.config(state="normal" if current_index < len(img_paths) - 1 else "disabled")

    def update_label_displays():
        current_img_path = img_paths[current_index]
        latest_df = pd.read_csv(CSV_PATH)
        row = latest_df.loc[latest_df["file_path"] == current_img_path]
        if row.empty:
            return
        orig_val = row["true_label"].values[0]
        pred_val = row["predicted_label"].values[0]
        upd_val = row["updated_true_label"].values[0]

        true_label_var.set(f"- {CLASS_LABELS.get(orig_val, orig_val)}")
        pred_label_var.set(f"- {CLASS_LABELS.get(pred_val, pred_val)}")

        if upd_val == REMOVED_LABEL:
            updated_label_var.set("- REMOVED")
            status_badge_var.set("MARKED FOR REMOVAL")
            status_badge_label.config(bg="#f8d7da", fg="#842029")
        elif upd_val != orig_val:
            updated_label_var.set(f"- {CLASS_LABELS.get(upd_val, upd_val)}")
            status_badge_var.set(f"CORRECTED ({orig_val} -> {upd_val})")
            status_badge_label.config(bg="#d4edda", fg="#155724")
        else:
            updated_label_var.set(f"- {CLASS_LABELS.get(upd_val, upd_val)}")
            status_badge_var.set("Not corrected (original label)")
            status_badge_label.config(bg="#e9ecef", fg="#495057")

    def show_at_index(idx):
        nonlocal current_index
        current_index = idx
        feedback_var.set("")
        update_enlarged_image(img_paths[current_index])
        update_nav_buttons()
        update_label_displays()
        render_gallery_window()
        update_position_label()
        window.update_idletasks()
        source_viewer.update_if_open(os.path.basename(img_paths[current_index]))

    def navigate_image(direction):
        next_idx = current_index + direction
        if 0 <= next_idx < len(img_paths):
            show_at_index(next_idx)

    def update_label_for_current_image(new_label):
        current_img_path = img_paths[current_index]
        latest_df = pd.read_csv(CSV_PATH)
        old_upd = latest_df.loc[latest_df["file_path"] == current_img_path, "updated_true_label"].values[0]
        orig_val = latest_df.loc[latest_df["file_path"] == current_img_path, "true_label"].values[0]
        latest_df.loc[latest_df["file_path"] == current_img_path, "updated_true_label"] = new_label
        latest_df.to_csv(CSV_PATH, index=False)

        update_label_displays()
        render_gallery_window()
        if new_label == REMOVED_LABEL:
            feedback_var.set("Marked for removal (excluded from Data_Out)")
        elif new_label == orig_val:
            feedback_var.set(f"Reverted to original: {new_label}")
        elif old_upd != new_label:
            feedback_var.set(f"Updated: {old_upd} -> {new_label}")
        else:
            feedback_var.set(f"Label is already: {new_label}")

        if on_change_callback:
            on_change_callback()

    prev_button = tk.Button(
        nav_frame, text="<", state="disabled", width=8, height=1, font=("Arial", 16, "bold"),
        command=lambda: navigate_image(-1),
    )
    prev_button.pack(side="left", padx=(40, 10))

    position_var = tk.StringVar(value="")
    tk.Label(nav_frame, textvariable=position_var, width=12, height=2, font=("Arial", 13, "bold"), relief="groove").pack(
        side="left", expand=True
    )

    next_button = tk.Button(
        nav_frame, text=">", state="disabled", width=8, height=1, font=("Arial", 16, "bold"),
        command=lambda: navigate_image(1),
    )
    next_button.pack(side="right", padx=(10, 40))

    canvas = tk.Canvas(gallery_frame)
    scroll_frame = ttk.Frame(canvas)
    scrollbar = Scrollbar(gallery_frame, orient="horizontal", command=canvas.xview)
    canvas.configure(xscrollcommand=scrollbar.set)
    scrollbar.pack(side="bottom", fill="x")
    canvas.pack(side="left", fill="both", expand=True)
    canvas.create_window((0, 0), window=scroll_frame, anchor="nw")

    for _, row in filtered_df.iterrows():
        img_path = row["file_path"]
        if os.path.exists(img_path):
            img_paths.append(img_path)

    if img_paths:
        start_idx = 0
        if initial_filename:
            for i, p in enumerate(img_paths):
                if os.path.basename(p) == initial_filename:
                    start_idx = i
                    break
        show_at_index(start_idx)
        window.focus_set()
        if open_source_preview:
            source_viewer.open_or_update(os.path.basename(img_paths[current_index]))

    all_labels = list(CLASS_LABELS.keys())
    for lbl in df["true_label"].unique():
        if lbl not in all_labels:
            all_labels.append(lbl)

    ttk.Label(right_frame_2, text="Relabel As:", font=("Arial", 12, "bold")).grid(row=0, column=0, pady=(10, 6), padx=10)
    for idx, lbl in enumerate(all_labels, start=1):
        full_name = CLASS_LABELS.get(lbl, lbl)
        btn = tk.Button(
            right_frame_2,
            text=f"{lbl}\n({full_name})" if full_name != lbl else lbl,
            width=20,
            height=2,
            command=lambda l=lbl: update_label_for_current_image(l),
        )
        btn.grid(row=idx, column=0, pady=4, padx=10)

    tk.Button(
        right_frame_2,
        text="Remove Annotation\n(Exclude from Data_Out)",
        width=20,
        height=2,
        bg="#dc3545",
        fg="white",
        font=("Arial", 9, "bold"),
        command=lambda: update_label_for_current_image(REMOVED_LABEL),
    ).grid(row=len(all_labels) + 1, column=0, pady=(14, 4), padx=10)

    window.bind("<Left>", lambda _e: navigate_image(-1))
    window.bind("<Right>", lambda _e: navigate_image(1))
