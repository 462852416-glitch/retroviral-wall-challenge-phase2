#!/usr/bin/env python3
"""Search pruned feature-group subsets and blend weights under LOFO.

This is still honest LOFO scoring, but selection is tuned on the same 57 samples,
so the best score should be treated as a local CV estimate rather than an unbiased future leaderboard score.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from analyze_feature_importance import FEATURE_GROUPS, assign_group, normalize01
from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


OUTPUT_DIR = Path("outputs/pruned_search")
# Focus the search on groups whose single-group ablation already helped or was nearly neutral.
# We deliberately keep foldseek / electrostatics / hydrophobicity fixed because they carried the model.
CANDIDATE_REMOVE_GROUPS = [
    "sasa",
    "thermostability",
    "physicochemical",
    "catalytic_triad",
    "metadata",
    "esm_if",
    "ramachandran",
]
BLEND_WEIGHTS = [0.25, 0.35, 0.4, 0.5, 0.6]


def build_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        # Use lighter search-time models; final selected config will be re-scored with full models.
        ("clf", ExtraTreesClassifier(n_estimators=160, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)),
    ])


def build_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(n_estimators=140, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])


def score_preds(y_true: np.ndarray, y_eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr_auc = float(average_precision_score(y_true, pred))
    ws = weighted_spearman(pred, y_eff, y_true)
    cls = cls_score(pr_auc, ws)
    return {"pr_auc": pr_auc, "weighted_spearman": ws, "cls": cls}


def run_models(df: pd.DataFrame, cols, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    families = df[cols.family_col].astype(str)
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

        clf = build_classifier()
        clf.fit(x_train, df.loc[train_mask, cols.label_col])
        clf_oof[test_mask.values] = clf.predict_proba(x_test)[:, 1]

    return clf_oof, reg_oof


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, cols, feature_cols = prepare_feature_table(Path("data/raw"))
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)

    group_to_features: dict[str, list[str]] = {}
    for feature in feature_cols:
        group_to_features.setdefault(assign_group(feature), []).append(feature)

    rows = []
    total = sum(1 for _ in itertools.chain.from_iterable(itertools.combinations(CANDIDATE_REMOVE_GROUPS, r) for r in range(len(CANDIDATE_REMOVE_GROUPS) + 1)))
    done = 0
    for r in range(len(CANDIDATE_REMOVE_GROUPS) + 1):
        for removed_groups_tuple in itertools.combinations(CANDIDATE_REMOVE_GROUPS, r):
            removed_groups = set(removed_groups_tuple)
            removed_features = [f for g in removed_groups for f in group_to_features.get(g, [])]
            kept = [f for f in feature_cols if f not in removed_features]
            clf_oof, reg_oof = run_models(df, cols, kept)
            reg_scaled = normalize01(reg_oof)
            for w_clf in BLEND_WEIGHTS:
                pred = w_clf * clf_oof + (1.0 - w_clf) * reg_scaled
                scored = score_preds(y_true, y_eff, pred)
                rows.append(
                    {
                        "removed_groups": "|".join(sorted(removed_groups)) if removed_groups else "",
                        "n_removed_groups": len(removed_groups),
                        "n_features": len(kept),
                        "w_clf": w_clf,
                        "w_reg": 1.0 - w_clf,
                        **scored,
                    }
                )
            done += 1
            if done % 10 == 0 or done == total:
                print(f"searched subsets: {done}/{total}", flush=True)

    results = pd.DataFrame(rows).sort_values(["cls", "weighted_spearman", "pr_auc"], ascending=False)
    results.to_csv(OUTPUT_DIR / "search_results.csv", index=False)
    best = results.iloc[0].to_dict()
    (OUTPUT_DIR / "best_config.json").write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(best, indent=2, ensure_ascii=False))
    print(f"saved -> {OUTPUT_DIR / 'search_results.csv'}")
    print(f"saved -> {OUTPUT_DIR / 'best_config.json'}")


if __name__ == "__main__":
    main()
