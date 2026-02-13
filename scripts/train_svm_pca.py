# scripts/train_svm_pca.py

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.genreclf.data_cleaning import load_and_clean

SEED = 11680395


def load_k_from_pca_json(pca_json_path: str, fallback_k: int) -> int:
    p = Path(pca_json_path)
    if not p.exists():
        print(f"[WARN] PCA json not found: {p}. Using fallback n_components={fallback_k}")
        return fallback_k

    try:
        data = json.loads(p.read_text())
    except Exception as e:
        print(f"[WARN] Failed to read PCA json ({p}): {e}. Using fallback n_components={fallback_k}")
        return fallback_k

    k = data.get("components_for_threshold", None)
    if isinstance(k, int) and k > 0:
        return k

    print(f"[WARN] 'components_for_threshold' not found in {p}. Using fallback n_components={fallback_k}")
    return fallback_k


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) load cleaned data
    X, y = load_and_clean(args.data_path, target_col=args.target_col)

    # 2) column types
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    # 3) preprocessing (match PCA analysis)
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


    if args.n_components is not None:
        n_components = int(args.n_components)
    else:
        n_components = load_k_from_pca_json(args.pca_json, fallback_k=args.fallback_components)


    pca = PCA(n_components=n_components, random_state=SEED)

    svm = LinearSVC(
        C=args.C,
        max_iter=args.max_iter,
        random_state=SEED,
    )

    clf = Pipeline([
        ("preprocess", preprocess),
        ("pca", pca),
        ("model", svm),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=SEED,
        stratify=y,
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    classes = clf.named_steps["model"].classes_.tolist()
    cm = confusion_matrix(y_test, y_pred, labels=clf.named_steps["model"].classes_)

    
    scores = clf.decision_function(X_test)  

    Y_true = label_binarize(y_test, classes=clf.named_steps["model"].classes_)
    auc_per_class = []
    support_per_class = Y_true.sum(axis=0).astype(float)

    for k in range(Y_true.shape[1]):
        if support_per_class[k] == 0:
            auc_per_class.append(np.nan)
            continue
        auc_k = roc_auc_score(Y_true[:, k], scores[:, k])
        auc_per_class.append(auc_k)


    auc_per_class = np.array(auc_per_class, dtype=float)
    auc_ovr_macro = float(np.nanmean(auc_per_class))


    weights = support_per_class.copy()
    weights[np.isnan(auc_per_class)] = 0.0
    if weights.sum() == 0:
        auc_ovr_weighted = auc_ovr_macro
    else:
        auc_ovr_weighted = float(np.nansum(auc_per_class * weights) / weights.sum())

    metrics = {
        "model": "PCA + LinearSVC",
        "accuracy": float(acc),
        "roc_auc_ovr_macro": float(auc_ovr_macro),
        "roc_auc_ovr_weighted": float(auc_ovr_weighted),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "random_seed": SEED,
        "target_col": args.target_col,
        "test_size": float(args.test_size),
        "C": float(args.C),
        "max_iter": int(args.max_iter),
        "n_components": int(n_components),
        "pca_json_source": str(args.pca_json) if args.n_components is None else None,
        "categorical_cols_detected": cat_cols,
        "numeric_cols_detected": num_cols,
    }



    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2, ensure_ascii=False))
    (out_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2, ensure_ascii=False))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    

    pca_var = clf.named_steps["pca"].explained_variance_ratio_
    (out_dir / "pca_explained_variance.json").write_text(
        json.dumps(pca_var.tolist(), indent=2, ensure_ascii=False)
    )

    print("[OK] PCA + SVM trained")
    print(f"n_components = {n_components}")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC OvR macro: {auc_ovr_macro:.4f}")
    print(f"ROC-AUC OvR weighted: {auc_ovr_weighted:.4f}")
    print(f"Outputs saved to: {out_dir}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/musicData.csv")
    parser.add_argument("--target-col", type=str, default="music_genre")
    parser.add_argument("--out-dir", type=str, default="outputs/svm_pca")

    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=5000)

    
    parser.add_argument("--n-components", type=int, default=None)
    parser.add_argument("--pca-json", type=str, default="outputs/pca/explained_variance.json")
    parser.add_argument("--fallback-components", type=int, default=20)

    args = parser.parse_args()
    main(args)
