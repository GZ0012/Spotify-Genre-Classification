# scripts/train_rf_feature_aggregate.py

import argparse
from pathlib import Path

import pandas as pd


def aggregate_feature_name(feature_name: str) -> str:

    if "_" in feature_name:
        return feature_name.split("_")[0]
    return feature_name


def main(args):
    in_csv = Path(args.importance_csv)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    if not in_csv.exists():
        raise FileNotFoundError(f"Input file not found: {in_csv}")

    df = pd.read_csv(in_csv)

    if "feature" not in df.columns or "importance" not in df.columns:
        raise ValueError("CSV must contain columns: feature, importance")

    # Aggregate importance by original feature
    df["base_feature"] = df["feature"].apply(aggregate_feature_name)

    agg_df = (
        df.groupby("base_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    agg_df.to_csv(out_csv, index=False)

    print("[OK] Aggregated feature importance saved")
    print(f"Input : {in_csv}")
    print(f"Output: {out_csv}")
    print("\nTop features:")
    print(agg_df.head(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--importance-csv",
        type=str,
        default="outputs/rf/feature_importance.csv",
        help="Column-level feature importance from train_rf.py",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="outputs/rf/feature_importance_aggregated.csv",
        help="Aggregated feature importance (original feature level)",
    )
    args = parser.parse_args()
    main(args)
