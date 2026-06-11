#!/usr/bin/env python3
"""Benchmark a few honest classical baselines under official LOFO scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


def run_lofo_predictions(df, cols, feature_cols, estimator, target: str) -> np.ndarray:
    families = df[cols.family_col].astype(str)
    preds = np.zeros(len(df), dtype=float)

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask
        x_train = df.loc[train_mask, feature_cols]
        x_test = df.loc[test_mask, feature_cols]

        if target == "active":
            y_train = df.loc[train_mask, cols.label_col]
            estimator.fit(x_train, y_train)
            preds[test_mask.values] = estimator.predict_proba(x_test)[:, 1]
        elif target == "efficiency":
            y_train = df.loc[train_mask, cols.efficiency_col].fillna(0)
            estimator.fit(x_train, y_train)
            preds[test_mask.values] = estimator.predict(x_test)
        else:
            raise ValueError(target)

    return preds


def score_predictions(name: str, y_true: np.ndarray, y_eff: np.ndarray, preds: np.ndarray) -> dict:
    pr_auc = float(average_precision_score(y_true, preds))
    w_spearman = weighted_spearman(preds, y_eff, y_true)
    cls = cls_score(pr_auc, w_spearman)
    return {
        "model": name,
        "pr_auc": pr_auc,
        "weighted_spearman": w_spearman,
        "cls": cls,
    }


def main() -> None:
    data_dir = Path("data/raw")
    out_path = Path("outputs/classical_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df, cols, feature_cols = prepare_feature_table(data_dir)
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)

    models: list[tuple[str, Pipeline, str]] = [
        (
            "logreg_classifier",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
            ]),
            "active",
        ),
        (
            "extra_trees_classifier",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=42)),
            ]),
            "active",
        ),
        (
            "rf_efficiency_regressor",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("reg", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42)),
            ]),
            "efficiency",
        ),
    ]

    results = []
    cached_preds: dict[str, np.ndarray] = {}
    for name, estimator, target in models:
        preds = run_lofo_predictions(df, cols, feature_cols, estimator, target)
        cached_preds[name] = preds
        results.append(score_predictions(name, y_true, y_eff, preds))

    # One simple blend: use a classifier for activity separation + regressor for high-end ranking.
    clf = cached_preds["extra_trees_classifier"]
    reg = cached_preds["rf_efficiency_regressor"]
    reg_min, reg_max = float(reg.min()), float(reg.max())
    reg_scaled = (reg - reg_min) / (reg_max - reg_min) if reg_max > reg_min else np.zeros_like(reg)
    blend = 0.4 * clf + 0.6 * reg_scaled
    results.append(score_predictions("blend_etclf_rfreg_0.4_0.6", y_true, y_eff, blend))

    results = sorted(results, key=lambda x: x["cls"], reverse=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
