# scripts/visualize/plot_confusion_matrix.py

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def row_normalize(cm: np.ndarray) -> np.ndarray:
    cm = cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return cm / row_sums


def top_confusions(cm_pct: np.ndarray, labels: list[str], top_k: int = 20) -> pd.DataFrame:
    """
    Return top confusing pairs excluding diagonal, based on row-normalized percentage.
    """
    rows = []
    n = cm_pct.shape[0]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rows.append((labels[i], labels[j], float(cm_pct[i, j])))

    df = pd.DataFrame(rows, columns=["true_label", "pred_label", "pct"])
    df = df.sort_values("pct", ascending=False).head(top_k).reset_index(drop=True)
    return df


def main(args):
    run_dir = Path(args.run_dir)

    cm_csv = Path(args.cm_csv) if args.cm_csv else run_dir / "confusion_matrix.csv"
    classes_json = Path(args.classes_json) if args.classes_json else run_dir / "classes.json"
    out_png = Path(args.out_png) if args.out_png else run_dir / f"confusion_matrix_{args.mode}.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)

    if not cm_csv.exists():
        raise FileNotFoundError(f"Confusion matrix CSV not found: {cm_csv}")
    if not classes_json.exists():
        raise FileNotFoundError(f"classes.json not found: {classes_json}")

    cm = pd.read_csv(cm_csv, header=None).values.astype(float)

    with open(classes_json, "r") as f:
        labels = json.load(f)

    if cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square: {cm.shape}")
    if len(labels) != cm.shape[0]:
        raise ValueError(f"Label count ({len(labels)}) must match matrix size ({cm.shape[0]})")

    # Optional: reduce to top-N labels to make plot readable
    if args.top_n is not None and args.top_n > 0 and args.top_n < len(labels):
        # choose top-N by support (row sum in counts matrix)
        supports = cm.sum(axis=1)
        idx = np.argsort(-supports)[: args.top_n]  # largest supports
        idx = np.sort(idx)  
        cm = cm[np.ix_(idx, idx)]
        labels = [labels[i] for i in idx]

    # Choose display matrix
    if args.mode == "percent":
        cm_disp = row_normalize(cm)
        fmt = "pct"
        title = args.title or "Confusion Matrix (Row-normalized)"
    else:
        cm_disp = cm
        fmt = "count"
        title = args.title or "Confusion Matrix (Counts)"

    # Plot
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_disp, vmin=0 if args.mode == "percent" else None, vmax=1 if args.mode == "percent" else None)

    ax.set_title(title)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # Annotate each cell
    for i in range(cm_disp.shape[0]):
        for j in range(cm_disp.shape[1]):
            if fmt == "pct":
                txt = f"{cm_disp[i, j]:.1%}"
            else:
                txt = f"{int(cm_disp[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(f"[OK] saved: {out_png}")

    # Optional: output top confusing pairs (only makes sense for percent mode)
    if args.mode == "percent":
        cm_pct = cm_disp 
        df_top = top_confusions(cm_pct, labels, top_k=args.top_confusions)
        out_csv = out_png.parent / "confusion_matrix_top_errors.csv"
        df_top.to_csv(out_csv, index=False)
        print(f"[OK] saved: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", type=str, default="outputs/rf", help="Directory containing confusion_matrix.csv + classes.json")

    parser.add_argument("--cm-csv", type=str, default=None)
    parser.add_argument("--classes-json", type=str, default=None)
    parser.add_argument("--out-png", type=str, default=None)

    parser.add_argument("--mode", choices=["percent", "count"], default="percent")
    parser.add_argument("--title", type=str, default=None)

    parser.add_argument("--top-n", type=int, default=None)

    parser.add_argument("--top-confusions", type=int, default=20)

    args = parser.parse_args()
    main(args)
