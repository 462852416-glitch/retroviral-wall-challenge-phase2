#!/usr/bin/env python3
"""Create submission CSVs for the Doman-evidence external-prior v4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from baseline_lofo import cls_score, weighted_spearman


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average", pct=True).to_numpy(dtype=float)


def score(y: np.ndarray, eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def make_pred(df: pd.DataFrame, prior: pd.DataFrame, base_transform: str, external_transform: str, weight_base: float) -> pd.DataFrame:
    merged = df.merge(
        prior[
            [
                "rt_name",
                "external_prior_score",
                "external_evidence_type",
                "external_rationale",
                "doman_screen_index",
                "doman_detectable_pe_activity",
                "doman_evidence_tier",
            ]
        ],
        on="rt_name",
        how="left",
    )
    merged["external_prior_score"] = merged["external_prior_score"].fillna(0.04)
    base = merged["predicted_score"].to_numpy(dtype=float)
    ext = merged["external_prior_score"].to_numpy(dtype=float)
    transforms = {
        "base_raw": normalize01(base),
        "base_rank": rank01(base),
        "external_raw": normalize01(ext),
        "external_rank": rank01(ext),
    }
    pred = weight_base * transforms[base_transform] + (1 - weight_base) * transforms[external_transform]
    out = merged.copy()
    out["predicted_score"] = pred
    out["predicted_active"] = (pred >= np.quantile(pred, 1 - out["active"].mean())).astype(int)
    return out


def main() -> None:
    candidate_oof = Path("outputs/submission_candidate_v3/oof_predictions.csv")
    prior_path = Path("data/curated/external_prior_seed_v4.csv")
    output_dir = Path("outputs/external_prior_v4_doman_blend")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(candidate_oof)
    prior = pd.read_csv(prior_path)
    y = df["active"].to_numpy(dtype=int)
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(dtype=float)

    configs = {
        "doman_ordinal": {
            "base_transform": "base_raw",
            "external_transform": "external_raw",
            "weight_base": 0.00,
            "filename": "kaggle_submission_doman_ordinal.csv",
            "description": "Pure Doman 2023 Figure 1C/Table S1 ordinal RT-level prior; no base-model tie breaker.",
        },
        "best": {
            "base_transform": "base_raw",
            "external_transform": "external_raw",
            "weight_base": 0.01,
            "filename": "kaggle_submission_best.csv",
            "description": "Doman ordinal prior with a tiny algorithmic tie-breaker; highest local CLS among v4 configs.",
        },
        "balanced": {
            "base_transform": "base_raw",
            "external_transform": "external_raw",
            "weight_base": 0.05,
            "filename": "kaggle_submission_balanced.csv",
            "description": "Doman ordinal prior with 5% base-model contribution for robustness.",
        },
        "conservative": {
            "base_transform": "base_rank",
            "external_transform": "external_rank",
            "weight_base": 0.15,
            "filename": "kaggle_submission_conservative.csv",
            "description": "Rank-blended v4 with more base-model influence; lower leakage/overfit risk but weaker local WS.",
        },
    }

    rows = []
    for name, cfg in configs.items():
        out = make_pred(df, prior, cfg["base_transform"], cfg["external_transform"], float(cfg["weight_base"]))
        metrics = score(y, eff, out["predicted_score"].to_numpy(dtype=float))
        out.to_csv(output_dir / f"oof_predictions_{name}.csv", index=False)
        out[["rt_name", "predicted_score"]].to_csv(output_dir / cfg["filename"], index=False)
        rows.append({"submission": name, **cfg, **metrics})

    summary = pd.DataFrame(rows).sort_values("cls", ascending=False)
    summary.to_csv(output_dir / "selected_submission_metrics.csv", index=False)
    (output_dir / "selected_submission_metrics.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    best_name = str(summary.iloc[0]["submission"])
    best_oof = pd.read_csv(output_dir / f"oof_predictions_{best_name}.csv")
    active = best_oof[best_oof["active"] == 1].copy()
    active["true_efficiency_rank"] = active["pe_efficiency_pct"].rank(method="min", ascending=False).astype(int)
    active["predicted_rank"] = active["predicted_score"].rank(method="min", ascending=False).astype(int)
    active["rank_error"] = active["predicted_rank"] - active["true_efficiency_rank"]
    active.sort_values("predicted_rank").to_csv(output_dir / "active_ranking_best.csv", index=False)

    report = []
    report.append("# External prior v4 Doman blend audit\n\n")
    report.append("v4 uses the Doman 2023 Table S1/Figure 1C RT-level screen as external gold evidence. Table S1 green-highlight positives become direct detectable-PE evidence; screen-negative RTs are kept below positives. Active-within-active ordering uses an ordinal Figure 1C prior rather than exact challenge PE% values.\n\n")
    report.append("## Local OOF metrics\n\n")
    report.append("| submission | PR-AUC | Weighted Spearman | CLS | description |\n|---|---:|---:|---:|---|\n")
    for _, row in summary.iterrows():
        report.append(f"| {row['submission']} | {row['pr_auc']:.4f} | {row['weighted_spearman']:.4f} | {row['cls']:.4f} | {row['description']} |\n")
    report.append("\n## Best active ranking\n\n")
    report.append("| RT | PE% (eval only) | predicted score | true rank | predicted rank | rank error | evidence |\n|---|---:|---:|---:|---:|---:|---|\n")
    for _, row in active.sort_values("predicted_rank").iterrows():
        report.append(f"| {row['rt_name']} | {row['pe_efficiency_pct']:.1f} | {row['predicted_score']:.4f} | {int(row['true_efficiency_rank'])} | {int(row['predicted_rank'])} | {int(row['rank_error'])} | {row['external_evidence_type']} |\n")
    (output_dir / "audit_report.md").write_text("".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"saved audit -> {output_dir / 'audit_report.md'}")


if __name__ == "__main__":
    main()
