import tkinter as tk
import pandas as pd
from config import  CSV_PATH

def show_label_update_window(filename):
    df = pd.read_csv(CSV_PATH)  # ✅ Load latest data
    unique_labels = df["true_label"].unique()  # Get unique true labels
    current_label = df.loc[df["filename"] == filename, "updated_true_label"].values[0]

    # ✅ Create 3rd window
    window = tk.Toplevel()
    window.title(f"Update Label for {filename}")

    # ✅ Define button properties
    button_height_px = 60  # Approximate height of each button (adjustable)
    padding_px = 10  # Space between buttons (adjustable)
    min_height = 150  # Minimum window height
    max_height = 1200  # Maximum window height to prevent oversized windows

    # ✅ Calculate dynamic window height
    button_count = len(unique_labels)
    total_height = min(max_height, max(min_height, (button_count * (button_height_px + padding_px)+50)))

    window.geometry(f"400x{total_height}")  # Adjust width & height

    # ✅ Show current label (Live Update)
    label_var = tk.StringVar(value=f"Current Updated True Label: {current_label}")
    label_display = tk.Label(window, textvariable=label_var, font=("Arial", 12, "bold"))
    label_display.pack(pady=10)

    # ✅ Create buttons for each label
    for lbl in unique_labels:
        btn = tk.Button(window, text=lbl, width=15, height=2,  # ⬅ Adjustable
                        command=lambda l=lbl: update_label_and_close(filename, l, window, label_var))
        btn.pack(pady=5)

def update_label_and_close(filename, new_label, window, label_var):
    df = pd.read_csv(CSV_PATH)
    df.loc[df["filename"] == filename, "updated_true_label"] = new_label
    df.to_csv(CSV_PATH, index=False)
    
    label_var.set(f"Current Updated Label: {new_label}")  # ✅ Live update UI
    window.after(500, window.destroy)  # ✅ Close window after 500ms
