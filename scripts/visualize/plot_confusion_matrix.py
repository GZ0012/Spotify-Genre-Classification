# scripts/visualize/plot_confusion_matrix.py

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(args):
    cm_csv = Path(args.cm_csv)
    classes_json = Path(args.classes_json)
    out_png = Path(args.out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    if not cm_csv.exists():
        raise FileNotFoundError(f"Confusion matrix CSV not found: {cm_csv}")
    if not classes_json.exists():
        raise FileNotFoundError(f"classes.json not found: {classes_json}")

    # Load confusion matrix (counts)
    cm = pd.read_csv(cm_csv, header=None).values.astype(float)

    
    with open(classes_json, "r") as f:
        labels = json.load(f)

    if cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square: {cm.shape}.")
    
    if len(labels) != cm.shape[0]:
        raise ValueError(
            f"Label count ({len(labels)}) must match confusion matrix size ({cm.shape[0]})."
        )

    # Row-normalize -> percentage
    row_sums = cm.sum(axis=1, keepdims=True)
    # Avoid division by zero (shouldn't happen, but safe)
    row_sums[row_sums == 0] = 1.0
    cm_pct = cm / row_sums

    # Plot
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_pct, vmin=0, vmax=1)

    ax.set_title("Confusion Matrix (Row-normalized)")
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # Annotate each cell as percentage
    for i in range(cm_pct.shape[0]):
        for j in range(cm_pct.shape[1]):
            ax.text(j, i, f"{cm_pct[i, j]:.1%}", ha="center", va="center", fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(f"Work! saved: {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cm-csv", type=str, default="outputs/rf/confusion_matrix.csv")
    parser.add_argument("--classes-json", type=str, default="outputs/rf/classes.json")
    parser.add_argument("--out-png", type=str, default="outputs/rf/confusion_matrix.png")
    args = parser.parse_args()
    main(args)
