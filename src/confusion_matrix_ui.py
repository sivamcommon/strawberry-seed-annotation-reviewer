import os
import shutil
import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd

from config import CSV_PATH, Data_Out_Path, REMOVED_LABEL
from src.data_loader import annotate_splits, crop_seed_from_source
from src.image_visualization_ui import show_image_visualization_window


def _get_changed_df():
    df = pd.read_csv(CSV_PATH)
    return df, df[df["updated_true_label"] != df["true_label"]].copy()


def show_changed_labels_window(on_change_callback=None):
    full_df, changed_df = _get_changed_df()
    if changed_df.empty:
        messagebox.showinfo("No Changes Yet", "No seed labels have been changed from their original label yet.")
        return

    win = tk.Toplevel()
    win.title(f"Changed Seed Labels ({len(changed_df)})")
    win.geometry("760x520")

    top = ttk.Frame(win)
    top.pack(fill="x", padx=12, pady=8)
    count_var = tk.StringVar(value=f"Total changed labels: {len(changed_df)}")
    ttk.Label(top, textvariable=count_var, font=("Arial", 12, "bold")).pack(side="left")

    cols = ("filename", "true_label", "predicted_label", "updated_true_label")
    tree = ttk.Treeview(win, columns=cols, show="headings", selectmode="browse")
    for col, heading, w in [
        ("filename", "Seed File", 280),
        ("true_label", "Original True", 130),
        ("predicted_label", "Predicted", 130),
        ("updated_true_label", "Updated Label", 150),
    ]:
        tree.heading(col, text=heading)
        tree.column(col, width=w, anchor="w")
    tree.pack(fill="both", expand=True, padx=12, pady=6)

    def refresh_table():
        _, cur_changed = _get_changed_df()
        tree.delete(*tree.get_children())
        for _, r in cur_changed.iterrows():
            tree.insert("", "end", values=(r["filename"], r["true_label"], r["predicted_label"], r["updated_true_label"]))
        count_var.set(f"Total changed labels: {len(cur_changed)}")
        if on_change_callback:
            on_change_callback()

    def open_all_changed_in_viewer(initial_filename=None, open_source_preview=False):
        latest_full, cur_changed = _get_changed_df()
        if cur_changed.empty:
            messagebox.showinfo("No Changes", "No changed labels left to inspect.")
            return
        show_image_visualization_window(
            true_label=None,
            predicted_label=None,
            df=latest_full,
            filtered_override=cur_changed,
            title_override=f"Review All Changed Labels ({len(cur_changed)})",
            on_change_callback=refresh_table,
            initial_filename=initial_filename,
            open_source_preview=open_source_preview,
        )

    def on_row_double_click(_event):
        sel = tree.selection()
        if not sel:
            return
        fname = tree.item(sel[0], "values")[0]
        open_all_changed_in_viewer(initial_filename=fname, open_source_preview=True)

    tree.bind("<Double-1>", on_row_double_click)

    def revert_selected():
        sel = tree.selection()
        if not sel:
            return
        fname = tree.item(sel[0], "values")[0]
        latest_full = pd.read_csv(CSV_PATH)
        orig = latest_full.loc[latest_full["filename"] == fname, "true_label"].values[0]
        latest_full.loc[latest_full["filename"] == fname, "updated_true_label"] = orig
        latest_full.to_csv(CSV_PATH, index=False)
        refresh_table()

    btn_bar = ttk.Frame(win)
    btn_bar.pack(fill="x", padx=12, pady=10)
    tk.Button(
        btn_bar,
        text="Inspect / Edit Changed Seeds in Viewer",
        font=("Arial", 10, "bold"),
        bg="#1f6feb",
        fg="white",
        padx=10,
        pady=5,
        command=open_all_changed_in_viewer,
    ).pack(side="left")
    tk.Button(
        btn_bar,
        text="Revert Selected to Original",
        font=("Arial", 10),
        padx=10,
        pady=5,
        command=revert_selected,
    ).pack(side="right")

    refresh_table()


def show_confusion_matrix():
    df = pd.read_csv(CSV_PATH)
    if df.empty:
        print("Error: dataset.csv is empty. Populate Data_In/ first.")
        return
    if "updated_true_label" not in df.columns or "predicted_label" not in df.columns:
        print("Error: CSV does not contain required columns.")
        return

    if "split" not in df.columns:
        df = annotate_splits(df)

    root = tk.Tk()
    root.title("Strawberry Seed Confusion Matrix Inspector (RF-DETR-S 10%)")

    main_frame = ttk.Frame(root)
    main_frame.pack(padx=20, pady=20)

    active_splits = set(df.loc[df["updated_true_label"] != REMOVED_LABEL, "split"].dropna().astype(str).unique())
    has_train_val = {"val", "train"}.issubset(active_splits)

    filter_frame = ttk.Frame(main_frame)
    filter_frame.grid(row=0, column=1, pady=(0, 12))
    ttk.Label(filter_frame, text="Split Filter:", font=("Arial", 10, "bold")).pack(side="left", padx=(0, 8))
    split_var = tk.StringVar(value="val" if has_train_val else "all")

    cm_container = ttk.Frame(main_frame)
    cm_container.grid(row=2, column=1)

    changed_btn_var = tk.StringVar(value="")

    def refresh_changed_count():
        _, changed_df = _get_changed_df()
        changed_btn_var.set(f"View Changed Labels ({len(changed_df)})")

    def render_matrix():
        for child in cm_container.winfo_children():
            child.destroy()

        cur_df = pd.read_csv(CSV_PATH)
        if "split" not in cur_df.columns:
            cur_df = annotate_splits(cur_df)

        active_df = cur_df[cur_df["updated_true_label"] != REMOVED_LABEL].copy()
        sel_split = split_var.get()
        if sel_split in ("val", "train"):
            active_df = active_df[active_df["split"] == sel_split]

        if active_df.empty:
            ttk.Label(cm_container, text="No active seeds in selected split.").pack(pady=20)
            return

        conf_matrix = pd.crosstab(active_df["predicted_label"], active_df["updated_true_label"])
        true_labels = list(conf_matrix.columns)
        predicted_labels = list(conf_matrix.index)

        y_lbl = tk.Label(cm_container, text="Predicted\n(RF-DETR-S 10%)", font=("Arial", 11, "bold"), anchor="center")
        y_lbl.grid(row=2, column=0, rowspan=len(predicted_labels), padx=(0, 10))

        tk.Label(cm_container, text=f"Updated True Labels [{sel_split.upper()} | n={len(active_df)}]", font=("Arial", 12, "bold")).grid(
            row=0, column=2, columnspan=len(true_labels), pady=(0, 5)
        )
        for j, true_label in enumerate(true_labels):
            tk.Label(cm_container, text=true_label, font=("Arial", 10, "bold"), padx=10, pady=5).grid(row=1, column=j + 2)

        for i, pred_label in enumerate(predicted_labels):
            tk.Label(cm_container, text=pred_label, font=("Arial", 10, "bold"), padx=10, pady=5).grid(row=i + 2, column=1)
            for j, true_label in enumerate(true_labels):
                count = int(conf_matrix.iloc[i, j])
                btn_text = str(count) if count > 0 else "-"
                is_diag = pred_label == true_label
                bg_col = "#d4edda" if (is_diag and count > 0) else ("#f8d7da" if count > 0 else "#f0f0f0")

                cell_df = active_df[
                    (active_df["updated_true_label"] == true_label) & (active_df["predicted_label"] == pred_label)
                ]
                btn = tk.Button(
                    cm_container,
                    text=btn_text,
                    width=7,
                    height=2,
                    bg=bg_col,
                    state="normal" if count > 0 else "disabled",
                    command=lambda tl=true_label, pl=pred_label, cdf=cell_df: show_image_visualization_window(
                        tl,
                        pl,
                        cur_df,
                        filtered_override=cdf,
                        title_override=f"[{sel_split.upper()}] True={tl} | Pred={pl} ({len(cdf)})",
                        on_change_callback=on_any_change,
                    ),
                )
                btn.grid(row=i + 2, column=j + 2, padx=5, pady=5)

    def on_any_change():
        refresh_changed_count()
        render_matrix()

    if has_train_val:
        split_opts = [("val", "Validation"), ("train", "Train"), ("all", "All Active")]
    else:
        split_opts = [("all", f"All Active ({int((df['updated_true_label'] != REMOVED_LABEL).sum())})")]
    for sp_val, sp_lbl in split_opts:
        ttk.Radiobutton(filter_frame, text=sp_lbl, value=sp_val, variable=split_var, command=render_matrix).pack(
            side="left", padx=6
        )

    actions_frame = ttk.Frame(main_frame)
    actions_frame.grid(row=4, column=1, pady=14)

    render_matrix()

    tk.Button(
        actions_frame,
        textvariable=changed_btn_var,
        font=("Arial", 11, "bold"),
        bg="#1f6feb",
        fg="white",
        padx=12,
        pady=6,
        command=lambda: show_changed_labels_window(on_change_callback=refresh_changed_count),
    ).pack(side="left", padx=(0, 10))

    tk.Button(
        actions_frame,
        text="Save Changes to Data_Out",
        font=("Arial", 11, "bold"),
        bg="green",
        fg="white",
        padx=12,
        pady=6,
        command=save_cleaned_dataset,
    ).pack(side="left")

    refresh_changed_count()
    root.mainloop()


def save_cleaned_dataset():
    df = pd.read_csv(CSV_PATH)
    if "updated_true_label" not in df.columns or "filename" not in df.columns:
        print("Error: Required columns missing in CSV.")
        return

    if os.path.exists(Data_Out_Path):
        shutil.rmtree(Data_Out_Path)
    os.makedirs(Data_Out_Path, exist_ok=True)

    kept_df = df[df["updated_true_label"] != REMOVED_LABEL]
    removed_df = df[df["updated_true_label"] == REMOVED_LABEL]

    for label in kept_df["updated_true_label"].unique():
        os.makedirs(os.path.join(Data_Out_Path, str(label)), exist_ok=True)

    copied = 0
    for _, row in kept_df.iterrows():
        src_path = row["file_path"]
        fname = str(row["filename"])
        dest_path = os.path.join(Data_Out_Path, str(row["updated_true_label"]), fname)
        crop = crop_seed_from_source(fname, fallback_path=src_path)
        if crop is not None:
            crop.save(dest_path, quality=95)
            copied += 1
        elif os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            copied += 1

    if not removed_df.empty:
        removed_df[["filename", "true_label", "predicted_label"]].to_csv(
            os.path.join(Data_Out_Path, "removed_annotations.csv"), index=False
        )

    relabeled_count = int((kept_df["updated_true_label"] != kept_df["true_label"]).sum())
    removed_count = int(len(removed_df))
    print(f"Cleaned dataset saved ({copied} images, {relabeled_count} relabeled, {removed_count} removed) to {Data_Out_Path}")
    messagebox.showinfo(
        "Saved",
        f"Saved {copied} seed images ({relabeled_count} relabeled, {removed_count} removed) to:\n{Data_Out_Path}",
    )


if __name__ == "__main__":
    show_confusion_matrix()
