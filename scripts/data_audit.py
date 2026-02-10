# scripts/data_audit.py

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.genreclf.data_cleaning import load_and_clean


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_and_clean(args.data_path, target_col=args.target_col)

    summary = {
        "data_path": args.data_path,
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "feature_columns": X.columns.tolist(),
        "target_col": args.target_col,
        "n_classes": int(y.nunique()),
        "class_counts": y.value_counts().to_dict(),
        "missing_by_col": pd.isna(X).sum().to_dict(),
        "categorical_cols_detected": X.select_dtypes(include="object").columns.tolist(),
        "numeric_cols_detected": X.select_dtypes(exclude="object").columns.tolist(),
    }

    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"[OK] wrote: {out_path}")
    print("Rows:", summary["n_rows"])
    print("Features:", summary["n_features"])
    print("Classes:", summary["n_classes"])
    print("Top classes:")
    print(y.value_counts().head(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/musicData.csv")
    parser.add_argument("--target-col", type=str, default="music_genre")
    parser.add_argument("--out-dir", type=str, default="outputs/audit")
    args = parser.parse_args()
    main(args)
