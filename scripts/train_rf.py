# scripts/train_rf.py

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.genreclf.data_cleaning import load_and_clean

SEED = 11680395


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

 
    X, y = load_and_clean(args.data_path, target_col=args.target_col)

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(exclude="object").columns.tolist()

    # preprocessing
    preprocess = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )

    # 4) model
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        random_state=SEED,
        n_jobs=-1,
    )

    clf = Pipeline([
        ("preprocess", preprocess),
        ("model", model),
    ])

    #train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=SEED,
        stratify=y,
    )

  
    clf.fit(X_train, y_train)


    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # save outputs
    metrics = {
        "model": "RandomForestClassifier",
        "accuracy": float(acc),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "random_seed": SEED,
        "target_col": args.target_col,
        "test_size": float(args.test_size),
        "n_estimators": int(args.n_estimators),
        "categorical_cols_detected": cat_cols,
        "numeric_cols_detected": num_cols,
    }

 
    classes = clf.classes_.tolist()

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2, ensure_ascii=False))
    (out_dir / "classification_report.json").write_text(json.dumps(report_dict, indent=2, ensure_ascii=False))
    np.savetxt(out_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")


    pre = clf.named_steps["preprocess"]
    rf = clf.named_steps["model"]

    feature_names = []
    feature_names.extend(num_cols)

    if len(cat_cols) > 0:
        ohe = pre.named_transformers_["cat"].named_steps["onehot"]
        ohe_names = ohe.get_feature_names_out(cat_cols).tolist()
        feature_names.extend(ohe_names)

    importances = rf.feature_importances_

    if len(importances) != len(feature_names):
        raise ValueError(
            f"Importance length ({len(importances)}) != feature_names length ({len(feature_names)})"
        )

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    print("[OK] Random Forest trained")
    print(f"Accuracy: {acc:.4f}")
    print(f"Outputs saved to: {out_dir}")
    print(f"Saved: metrics.json, classes.json, classification_report.json, confusion_matrix.csv, feature_importance.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="data/musicData.csv")
    parser.add_argument("--target-col", type=str, default="music_genre")
    parser.add_argument("--out-dir", type=str, default="outputs/rf")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()
    main(args)
