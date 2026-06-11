#!/usr/bin/env python3
"""Blend candidate scores with a curated external prior and evaluate locally."""

from __future__ import annotations

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-oof", type=Path, default=Path("outputs/submission_candidate_v3/oof_predictions.csv"))
    parser.add_argument("--external-prior", type=Path, default=Path("data/curated/external_prior_seed.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/external_prior_blend"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.candidate_oof)
    prior = pd.read_csv(args.external_prior)
    merged = df.merge(prior[["rt_name", "external_prior_score", "external_evidence_type", "external_rationale"]], on="rt_name", how="left")
    merged["external_prior_score"] = merged["external_prior_score"].fillna(0.15)

    y = merged["active"].to_numpy(dtype=int)
    eff = merged["pe_efficiency_pct"].fillna(0).to_numpy(dtype=float)
    base = merged["predicted_score"].to_numpy(dtype=float)
    ext_raw = merged["external_prior_score"].to_numpy(dtype=float)

    rows = []
    preds: dict[str, np.ndarray] = {}
    transforms = {
        "base_raw": normalize01(base),
        "base_rank": rank01(base),
        "external_raw": normalize01(ext_raw),
        "external_rank": rank01(ext_raw),
    }
    for name, pred in transforms.items():
        preds[name] = pred
        rows.append({"candidate": name, "weight_base": None, "base_transform": "", "external_transform": "", **score(y, eff, pred)})

    for base_name in ["base_raw", "base_rank"]:
        for ext_name in ["external_raw", "external_rank"]:
            b = transforms[base_name]
            e = transforms[ext_name]
            for w in np.linspace(0, 1, 101):
                pred = w * b + (1 - w) * e
                key = f"{base_name}_{ext_name}_w{w:.2f}"
                preds[key] = pred
                rows.append({
                    "candidate": key,
                    "weight_base": float(w),
                    "base_transform": base_name,
                    "external_transform": ext_name,
                    **score(y, eff, pred),
                })

    res = pd.DataFrame(rows).sort_values(["cls", "pr_auc", "weighted_spearman"], ascending=False)
    res.to_csv(args.output_dir / "search_results.csv", index=False)
    best = res.iloc[0].to_dict()
    (args.output_dir / "best_config.json").write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")

    best_pred = preds[best["candidate"]]
    out = merged.copy()
    out["predicted_score_external_prior_blend"] = best_pred
    out["predicted_score"] = best_pred
    out["predicted_active"] = (best_pred >= np.quantile(best_pred, 1 - y.mean())).astype(int)
    out.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    out[["rt_name", "predicted_active", "predicted_score"]].to_csv(args.output_dir / "predictions.csv", index=False)
    out[["rt_name", "predicted_score"]].to_csv(args.output_dir / "kaggle_submission.csv", index=False)

    print(res.head(20).to_string(index=False))
    print("BEST")
    print(json.dumps(best, indent=2, ensure_ascii=False))
    print(f"saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
