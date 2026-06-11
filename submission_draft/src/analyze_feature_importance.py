#!/usr/bin/env python3
"""Analyze feature-group ablation and tree-based importance under honest LOFO.

Outputs:
- outputs/feature_analysis/group_ablation.csv
- outputs/feature_analysis/feature_importance.csv
- outputs/feature_analysis/summary.json
- outputs/feature_analysis/report.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


OUTPUT_DIR = Path("outputs/feature_analysis")


def build_classifier() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=42)),
    ])


def build_regressor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42)),
    ])


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def score_preds(y_true: np.ndarray, y_eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr_auc = float(average_precision_score(y_true, pred))
    ws = weighted_spearman(pred, y_eff, y_true)
    cls = cls_score(pr_auc, ws)
    return {
        "pr_auc": pr_auc,
        "weighted_spearman": ws,
        "cls": cls,
    }


def run_blend_lofo(df: pd.DataFrame, cols, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    blend = 0.4 * clf_oof + 0.6 * normalize01(reg_oof)
    return blend, clf_oof, reg_oof


FEATURE_GROUPS = {
    "esm_if": {"perplexity", "log_likelihood"},
    "physicochemical": {"instability_index", "gravy", "helix_beta_ratio"},
    "charge_solubility": {"net_charge", "camsol"},
    "thermostability": {
        "t40_raw", "t45_raw", "t50_raw", "t55_raw", "t60_raw", "t65_raw", "t70_raw", "t75_raw", "t80_raw",
        "thermophilicity_num",
    },
    "catalytic_triad": {"triad_found_bin", "D1_D2_dist", "D2_D3_dist", "triad_best_rmsd"},
    "structural_contacts": {
        "hydrophobic_per_res", "salt_per_res", "hbonds_per_res", "pocket_hydrophobic_per_res", "pocket_hbonds_per_res",
    },
    "hydrophobicity": {
        "whole_mean_hydrophobicity", "whole_std_hydrophobicity", "yxdd_hydrophobic_fraction", "yxdd_mean_hydrophobicity",
        "yxdd_std_hydrophobicity",
    },
    "active_site_geometry": {
        "hairpin_pass", "yxdd_y_is_strand", "yxdd_x_is_turn", "yxdd_d1_is_turn", "yxdd_d2_is_strand",
        "hairpin_confidence",
    },
    "sasa": {"sasa_per_res", "apolar_ratio", "mean_rsasa", "pocket_mean_rsasa", "nterm_avg_sasa"},
    "ramachandran": {"rama_fav", "rama_out"},
    "electrostatics": {
        "overall_mean_pot", "fingers_mean_pot", "motif12_mean_pot", "lpqg_sp_3A_mean_pot", "yxdd_5A_mean_pot",
        "palm_mean_pot", "thumb_mean_pot", "connection_mean_pot",
    },
    "foldseek": {
        "foldseek_best_TM", "foldseek_best_LDDT", "foldseek_best_fident", "foldseek_TM_HIV1", "foldseek_TM_MMLV",
        "foldseek_TM_MMLVPE", "foldseek_TM_Retron", "foldseek_TM_LTRRetrotransposon", "foldseek_TM_Group2Intron",
        "foldseek_TM_Telomerase",
    },
    "metadata": {"seq_length", "n_residues", "protein_length_aa"},
}


def assign_group(feature: str) -> str:
    for group, names in FEATURE_GROUPS.items():
        if feature in names:
            return group
    if feature == "rt_family":
        return "metadata"
    return "other"


def group_feature_map(feature_cols: list[str]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for feature in feature_cols:
        group = assign_group(feature)
        mapping.setdefault(group, []).append(feature)
    return mapping


def compute_importance(df: pd.DataFrame, cols, feature_cols: list[str]) -> pd.DataFrame:
    families = df[cols.family_col].astype(str)
    clf_sum = np.zeros(len(feature_cols), dtype=float)
    reg_sum = np.zeros(len(feature_cols), dtype=float)

    for family in sorted(families.unique()):
        train_mask = families != family
        x_train = df.loc[train_mask, feature_cols]

        clf = build_classifier()
        clf.fit(x_train, df.loc[train_mask, cols.label_col])
        clf_imp = clf.named_steps["clf"].feature_importances_

        reg = build_regressor()
        reg.fit(x_train, df.loc[train_mask, cols.efficiency_col].fillna(0))
        reg_imp = reg.named_steps["reg"].feature_importances_

        clf_sum += clf_imp
        reg_sum += reg_imp

    clf_avg = clf_sum / families.nunique()
    reg_avg = reg_sum / families.nunique()
    blend_score = 0.4 * normalize01(clf_avg) + 0.6 * normalize01(reg_avg)

    out = pd.DataFrame(
        {
            "feature": feature_cols,
            "group": [assign_group(f) for f in feature_cols],
            "clf_importance": clf_avg,
            "reg_importance": reg_avg,
            "blend_importance": blend_score,
        }
    ).sort_values(["blend_importance", "reg_importance", "clf_importance"], ascending=False)
    return out.reset_index(drop=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, cols, feature_cols = prepare_feature_table(Path("data/raw"))
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)

    base_blend, _, _ = run_blend_lofo(df, cols, feature_cols)
    baseline = score_preds(y_true, y_eff, base_blend)

    group_map = group_feature_map(feature_cols)
    ablation_rows = []
    for group, cols_in_group in sorted(group_map.items()):
        kept = [c for c in feature_cols if c not in cols_in_group]
        pred, _, _ = run_blend_lofo(df, cols, kept)
        scored = score_preds(y_true, y_eff, pred)
        ablation_rows.append(
            {
                "group": group,
                "n_features_removed": len(cols_in_group),
                "removed_features": "|".join(cols_in_group),
                **scored,
                "delta_pr_auc": scored["pr_auc"] - baseline["pr_auc"],
                "delta_weighted_spearman": scored["weighted_spearman"] - baseline["weighted_spearman"],
                "delta_cls": scored["cls"] - baseline["cls"],
            }
        )

    ablation_df = pd.DataFrame(ablation_rows).sort_values("delta_cls")
    ablation_df.to_csv(OUTPUT_DIR / "group_ablation.csv", index=False)

    importance_df = compute_importance(df, cols, feature_cols)
    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top_groups = (
        ablation_df.loc[:, ["group", "n_features_removed", "cls", "delta_cls", "delta_pr_auc", "delta_weighted_spearman"]]
        .head(8)
        .to_dict(orient="records")
    )
    top_features = importance_df.head(15).to_dict(orient="records")

    summary = {
        "baseline": baseline,
        "n_features": len(feature_cols),
        "n_groups": len(group_map),
        "top_harmful_ablations": top_groups,
        "top_features": top_features,
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    top_groups_md = "\n".join(
        f"- `{row['group']}`: ΔCLS={row['delta_cls']:.4f}, ΔPR-AUC={row['delta_pr_auc']:.4f}, ΔWS={row['delta_weighted_spearman']:.4f}"
        for row in top_groups[:6]
    )
    top_features_md = "\n".join(
        f"- `{row['feature']}` ({row['group']}): blend={row['blend_importance']:.4f}, reg={row['reg_importance']:.4f}, clf={row['clf_importance']:.4f}"
        for row in top_features[:12]
    )
    report = f"""# Feature Analysis Report\n\n## Baseline\n\n- PR-AUC: {baseline['pr_auc']:.4f}\n- Weighted Spearman: {baseline['weighted_spearman']:.4f}\n- CLS: {baseline['cls']:.4f}\n\n## Most Important Feature Groups (ablation hurts most)\n\n{top_groups_md}\n\n## Top Individual Features\n\n{top_features_md}\n"""
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"saved -> {OUTPUT_DIR / 'group_ablation.csv'}")
    print(f"saved -> {OUTPUT_DIR / 'feature_importance.csv'}")
    print(f"saved -> {OUTPUT_DIR / 'summary.json'}")
    print(f"saved -> {OUTPUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
