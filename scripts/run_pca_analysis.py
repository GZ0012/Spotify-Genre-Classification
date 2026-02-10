# scripts/run_pca_analysis.py

import sys
from pathlib import Path

# --- make project root importable ---
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json

import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

from src.genreclf.data_cleaning import load_and_clean

SEED = 11680395


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


    X, y = load_and_clean(args.data_path, target_col=args.target_col)

    # 2) column types
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    # preprocessing (numeric scaling is CRITICAL for PCA)
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )

    X_proc = preprocess.fit_transform(X)
    n_features = X_proc.shape[1]

  
    pca = PCA(n_components=n_features, random_state=SEED)
    X_pca = pca.fit_transform(X_proc)

    explained = pca.explained_variance_ratio_
    cum_explained = np.cumsum(explained)

    # determine components for target variance (default 95%)
    k_target = int(np.searchsorted(cum_explained, args.variance_threshold) + 1)

    var_info = {
        "n_original_features": int(n_features),
        "variance_threshold": args.variance_threshold,
        "components_for_threshold": k_target,
        "explained_variance_ratio": explained.tolist(),
        "cumulative_explained_variance": cum_explained.tolist(),
        "numeric_cols": num_cols,
        "categorical_cols": cat_cols,
        "scaling": "StandardScaler on numeric features only",
    }

    (out_dir / "explained_variance.json").write_text(
        json.dumps(var_info, indent=2, ensure_ascii=False)
    )

    # 7) plot cumulative explained variance
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        range(1, n_features + 1),
        cum_explained,
        marker="o",
    )

    ax.axhline(
        args.variance_threshold,
        linestyle="--",
        label=f"{int(args.variance_threshold * 100)}% variance",
    )
    ax.axvline(
        k_target,
        linestyle="--",
        label=f"{k_target} components",
    )

    ax.set_xlim(1, n_features)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA Explained Variance (with scaling)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_dir / "explained_variance.png", dpi=200)
    plt.close(fig)

    print("[OK] PCA analysis completed")
    print(f"Total features after preprocessing: {n_features}")
    print(f"{int(args.variance_threshold * 100)}% variance reached at: {k_target} components")
    print(f"Outputs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/musicData.csv")
    parser.add_argument("--target-col", type=str, default="music_genre")
    parser.add_argument("--out-dir", type=str, default="outputs/pca")
    parser.add_argument(
        "--variance-threshold",
        type=float,
        default=0.95,
        help="Target cumulative explained variance (default: 0.95)",
    )
    args = parser.parse_args()
    main(args)
