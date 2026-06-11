#!/usr/bin/env python3
"""Train the current best honest LOFO model and export predictions/metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


def build_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42)),
    ])


def build_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=42)),
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/best_blend"))
    parser.add_argument("--model", choices=["blend", "rf_reg"], default="blend")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, cols, feature_cols = prepare_feature_table(args.data_dir)
    families = df[cols.family_col].astype(str)
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    reg_oof = np.zeros(len(df), dtype=float)
    clf_oof = np.zeros(len(df), dtype=float)

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask
        x_train = df.loc[train_mask, feature_cols]
        x_test = df.loc[test_mask, feature_cols]

        reg = build_regressor()
        reg.fit(x_train, df.loc[train_mask, cols.efficiency_col].fillna(0))
        reg_oof[test_mask.values] = reg.predict(x_test)

        if args.model == "blend":
            clf = build_classifier()
            clf.fit(x_train, df.loc[train_mask, cols.label_col])
            clf_oof[test_mask.values] = clf.predict_proba(x_test)[:, 1]

        print(f"[LOFO] family={family:>20} train={train_mask.sum():>3} test={test_mask.sum():>3}")

    if args.model == "rf_reg":
        oof_scores = reg_oof
    else:
        reg_min, reg_max = float(reg_oof.min()), float(reg_oof.max())
        reg_scaled = (reg_oof - reg_min) / (reg_max - reg_min) if reg_max > reg_min else np.zeros_like(reg_oof)
        oof_scores = 0.4 * clf_oof + 0.6 * reg_scaled

    oof = df[[cols.name_col, cols.family_col, cols.label_col, cols.efficiency_col]].copy()
    oof["predicted_score"] = oof_scores

    pr_auc = float(average_precision_score(y_true, oof_scores))
    ws = weighted_spearman(oof_scores, y_eff, y_true)
    cls = cls_score(pr_auc, ws)
    metrics = {
        "model": "blend_etclf_rfreg_0.4_0.6" if args.model == "blend" else "rf_efficiency_regressor",
        "n_samples": int(len(df)),
        "n_families": int(df[cols.family_col].nunique()),
        "n_features": int(len(feature_cols)),
        "pr_auc": pr_auc,
        "weighted_spearman": ws,
        "cls": cls,
    }

    oof_path = args.output_dir / "oof_predictions.csv"
    submission_path = args.output_dir / "submission.csv"
    metrics_path = args.output_dir / "metrics.json"

    oof.to_csv(oof_path, index=False)
    oof[[cols.name_col, "predicted_score"]].to_csv(submission_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"saved -> {oof_path}")
    print(f"saved -> {submission_path}")
    print(f"saved -> {metrics_path}")


if __name__ == "__main__":
    main()
