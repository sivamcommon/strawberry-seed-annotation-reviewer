import argparse
import os
import sys
import pandas as pd

# Ensure src/ is in Python's import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

from config import CSV_PATH, DATA_DIR
from src.data_loader import create_initial_csv, update_predictions_from_csv, update_predictions_with_convnext
from src.confusion_matrix_ui import show_confusion_matrix


def has_valid_existing_csv():
    if not os.path.exists(CSV_PATH):
        return False
    try:
        df = pd.read_csv(CSV_PATH)
        required = {"filename", "file_path", "true_label", "updated_true_label", "predicted_label"}
        return not df.empty and required.issubset(df.columns)
    except Exception:
        return False


def reconcile_csv_paths():
    """Update stale file_path entries if the app folder was moved, preserving all label edits."""
    df = pd.read_csv(CSV_PATH)
    fixed = 0
    new_paths = []
    for _, row in df.iterrows():
        cur_path = str(row["file_path"])
        if os.path.exists(cur_path):
            new_paths.append(cur_path)
            continue
        candidate = os.path.join(DATA_DIR, str(row["true_label"]), str(row["filename"]))
        if os.path.exists(candidate):
            new_paths.append(candidate)
            fixed += 1
        else:
            new_paths.append(cur_path)
    if fixed:
        df["file_path"] = new_paths
        df.to_csv(CSV_PATH, index=False)
        print(f"Updated {fixed} moved image path(s) in {CSV_PATH} (edits preserved).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strawberry Seed Confusion Matrix Inspector")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Rebuild dataset.csv from Data_In/ and re-run model predictions (overwrites unsaved edits)",
    )
    parser.add_argument(
        "--refresh-preds",
        action="store_true",
        help="Re-run active model predictions (RF-DETR / ConvNeXt) on dataset.csv while preserving all label edits",
    )
    args = parser.parse_args()

    if args.reset or not has_valid_existing_csv():
        create_initial_csv()
        update_predictions_from_csv()
    else:
        reconcile_csv_paths()
        if args.refresh_preds:
            update_predictions_from_csv()
        print(f"Resuming existing {CSV_PATH} (pass --reset to rebuild from Data_In/).")

    show_confusion_matrix()
