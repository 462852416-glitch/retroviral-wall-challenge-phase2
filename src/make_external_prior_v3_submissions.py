#!/usr/bin/env python3
"""Create best/balanced/conservative submission CSVs for external-prior v3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_lofo import cls_score, weighted_spearman
from sklearn.metrics import average_precision_score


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
        prior[["rt_name", "external_prior_score", "external_evidence_type", "external_rationale"]],
        on="rt_name",
        how="left",
    )
    merged["external_prior_score"] = merged["external_prior_score"].fillna(0.12)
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
    prior_path = Path("data/curated/external_prior_seed_v3.csv")
    output_dir = Path("outputs/external_prior_v3_blend")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(candidate_oof)
    prior = pd.read_csv(prior_path)
    y = df["active"].to_numpy(dtype=int)
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(dtype=float)

    configs = {
        "best": {
            "base_transform": "base_raw",
            "external_transform": "external_raw",
            "weight_base": 0.01,
            "filename": "kaggle_submission_best.csv",
            "description": "Highest local CLS; almost pure evidence-weighted prior with tiny algorithmic tie-breaker.",
        },
        "balanced": {
            "base_transform": "base_raw",
            "external_transform": "external_rank",
            "weight_base": 0.25,
            "filename": "kaggle_submission_balanced.csv",
            "description": "Keeps strong external-prior ordering but gives 25% weight to algorithmic v3 scores.",
        },
        "conservative": {
            "base_transform": "base_rank",
            "external_transform": "external_rank",
            "weight_base": 0.35,
            "filename": "kaggle_submission_conservative.csv",
            "description": "More algorithmic/base-model influence to reduce dependence on exact curated-prior magnitudes.",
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
    (output_dir / "selected_submission_metrics.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
