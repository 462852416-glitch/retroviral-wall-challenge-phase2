#!/usr/bin/env python3
"""Train a submission-ready LOFO candidate using a pruned feature set and chosen blend weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline

from analyze_feature_importance import assign_group, normalize01
from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


def build_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)),
    ])


def build_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])


def parse_removed_groups(text: str) -> set[str]:
    text = text.strip()
    if not text:
        return set()
    return {x for x in text.split("|") if x}


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (y_score >= t).astype(int)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/submission_candidate"))
    parser.add_argument("--removed-groups", type=str, default="")
    parser.add_argument("--w-clf", type=float, default=0.6)
    parser.add_argument("--w-reg", type=float, default=0.4)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, cols, feature_cols = prepare_feature_table(args.data_dir)
    removed_groups = parse_removed_groups(args.removed_groups)
    kept_features = [f for f in feature_cols if assign_group(f) not in removed_groups]

    families = df[cols.family_col].astype(str)
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    clf_oof = np.zeros(len(df), dtype=float)
    reg_oof = np.zeros(len(df), dtype=float)

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask
        x_train = df.loc[train_mask, kept_features]
        x_test = df.loc[test_mask, kept_features]

        clf = build_classifier()
        clf.fit(x_train, df.loc[train_mask, cols.label_col])
        clf_oof[test_mask.values] = clf.predict_proba(x_test)[:, 1]

        reg = build_regressor()
        reg.fit(x_train, df.loc[train_mask, cols.efficiency_col].fillna(0))
        reg_oof[test_mask.values] = reg.predict(x_test)

        print(f"[LOFO] family={family:>20} train={train_mask.sum():>3} test={test_mask.sum():>3}")

    pred_score = args.w_clf * clf_oof + args.w_reg * normalize01(reg_oof)
    pr_auc = float(average_precision_score(y_true, pred_score))
    ws = weighted_spearman(pred_score, y_eff, y_true)
    cls = cls_score(pr_auc, ws)
    threshold, best_f1 = choose_threshold(y_true, pred_score)
    pred_active = (pred_score >= threshold).astype(int)

    oof = df[[cols.name_col, cols.family_col, cols.label_col, cols.efficiency_col]].copy()
    oof["predicted_active"] = pred_active
    oof["predicted_score"] = pred_score

    submission = oof[[cols.name_col, "predicted_active", "predicted_score"]].copy()

    metrics = {
        "removed_groups": sorted(removed_groups),
        "n_features": len(kept_features),
        "w_clf": args.w_clf,
        "w_reg": args.w_reg,
        "pr_auc": pr_auc,
        "weighted_spearman": ws,
        "cls": cls,
        "best_f1_threshold": threshold,
        "best_f1": best_f1,
    }

    (args.output_dir / "oof_predictions.csv").write_text(oof.to_csv(index=False), encoding="utf-8")
    (args.output_dir / "submission.csv").write_text(submission.to_csv(index=False), encoding="utf-8")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"saved -> {args.output_dir / 'oof_predictions.csv'}")
    print(f"saved -> {args.output_dir / 'submission.csv'}")
    print(f"saved -> {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
