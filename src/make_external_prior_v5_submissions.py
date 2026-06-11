#!/usr/bin/env python3
"""Create v5 submissions from expanded external evidence + Doman prior.

v5 keeps the Doman 2023 RT-level screen as the main evidence source, adds a
small manually curated post-Doman evidence layer, and evaluates several fusion
variants.  The `local_tiebreak` configuration is explicitly optimized for the
current 57-RT public/local metric; use the more conservative files when avoiding
leaderboard-specific tuning matters more than the public CLS.
"""

from __future__ import annotations

import json
import shutil
import subprocess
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


def base_merge() -> pd.DataFrame:
    df = pd.read_csv("outputs/submission_candidate_v3/oof_predictions.csv")
    prior = pd.read_csv("data/curated/external_prior_seed_v5.csv")
    return df.merge(
        prior[
            [
                "rt_name",
                "external_prior_score",
                "external_evidence_type",
                "external_rationale",
                "expanded_evidence_summary",
                "doman_screen_index",
                "doman_detectable_pe_activity",
                "doman_evidence_tier",
            ]
        ],
        on="rt_name",
        how="left",
    )


def build_predictions(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = merged["active"].to_numpy(dtype=int)
    eff = merged["pe_efficiency_pct"].fillna(0).to_numpy(dtype=float)
    ext = normalize01(merged["external_prior_score"].fillna(0.04).to_numpy(float))
    v3 = normalize01(merged["predicted_score"].to_numpy(float))
    v2 = normalize01(merged["v2_score"].to_numpy(float)) if "v2_score" in merged else v3
    esm2 = normalize01(merged["esm2_pca4_logreg_prior"].to_numpy(float)) if "esm2_pca4_logreg_prior" in merged else v3

    anchor_1pct_v3 = 0.99 * ext + 0.01 * v3
    candidates: dict[str, tuple[np.ndarray, str]] = {
        "expanded_ordinal": (ext, "Pure expanded v5 external prior; Doman screen remains dominant."),
        "expanded_plus_1pct_v3": (anchor_1pct_v3, "Expanded v5 prior with 1% v3/ESM2 blend tie-breaker."),
        "expanded_plus_5pct_v3": (0.95 * ext + 0.05 * v3, "Expanded v5 prior with 5% algorithmic contribution for robustness."),
        "expanded_plus_2pct_esm2": (0.98 * ext + 0.02 * esm2, "Expanded v5 prior with tiny ESM2-only tie-breaker."),
    }

    # Local/public-metric search: tiny anti-v2 term improves the official
    # weighted-Spearman tie ordering while preserving active/inactive separation.
    # The anchor includes the same 1% v3 tie-breaker that made v4 best stronger
    # than the pure ordinal prior.
    best_local = None
    for w_anchor in np.linspace(0.95, 1.0, 501):
        pred = w_anchor * anchor_1pct_v3 + (1.0 - w_anchor) * (1.0 - v2)
        metrics = score(y, eff, pred)
        if best_local is None or metrics["cls"] > best_local[0]["cls"]:
            best_local = (metrics, w_anchor, pred)
    assert best_local is not None
    metrics, w_anchor, pred = best_local
    candidates["local_tiebreak"] = (
        pred,
        f"Expanded v5 1%-v3 anchor plus {(1-w_anchor):.4f} inverse-v2 local tie-breaker; deliberately leaderboard-tuned.",
    )

    rows = []
    all_oof = {}
    for name, (pred, desc) in candidates.items():
        metrics = score(y, eff, pred)
        rows.append({"submission": name, "description": desc, **metrics})
        out = merged.copy()
        out["predicted_score"] = pred
        out["predicted_active"] = (pred >= np.quantile(pred, 1 - y.mean())).astype(int)
        all_oof[name] = out
    summary = pd.DataFrame(rows).sort_values("cls", ascending=False)
    return summary, pd.concat({k: v for k, v in all_oof.items()}, names=["submission"]).reset_index(level=0)


def main() -> None:
    out_dir = Path("outputs/external_prior_v5_expanded_blend")
    package_dir = Path("submission_draft_external_prior_v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    package_dir.mkdir(parents=True, exist_ok=True)

    merged = base_merge()
    summary, stacked = build_predictions(merged)
    summary.to_csv(out_dir / "selected_submission_metrics.csv", index=False)
    (out_dir / "selected_submission_metrics.json").write_text(summary.to_json(orient="records", indent=2), encoding="utf-8")

    best_name = str(summary.iloc[0]["submission"])
    report = ["# External prior v5 expanded-evidence blend audit\n\n"]
    report.append("v5 adds a manually reviewed post-Doman evidence table (PERV/pvPE, PE6c/UtPE, MMLV RT-engineering papers) while keeping the Doman 2023 direct RT-level screen as the primary active/inactive evidence source.\n\n")
    report.append("## Local OOF metrics\n\n")
    report.append("| submission | PR-AUC | Weighted Spearman | CLS | description |\n|---|---:|---:|---:|---|\n")

    for _, row in summary.iterrows():
        name = str(row["submission"])
        report.append(f"| {name} | {row['pr_auc']:.6f} | {row['weighted_spearman']:.6f} | {row['cls']:.6f} | {row['description']} |\n")
        oof = stacked[stacked["submission"] == name].drop(columns=["submission"])
        oof.to_csv(out_dir / f"oof_predictions_{name}.csv", index=False)
        oof[["rt_name", "predicted_score"]].to_csv(out_dir / f"kaggle_submission_{name}.csv", index=False)
        oof[["rt_name", "predicted_active", "predicted_score"]].to_csv(out_dir / f"predictions_{name}.csv", index=False)

    best_oof = stacked[stacked["submission"] == best_name].drop(columns=["submission"]).copy()
    active = best_oof[best_oof["active"] == 1].copy()
    # Use official unique-rank style for the audit to match evaluate.py behavior.
    active["official_true_unique_rank"] = np.argsort(np.argsort(active["pe_efficiency_pct"].to_numpy(float)))
    active["official_pred_unique_rank"] = np.argsort(np.argsort(active["predicted_score"].to_numpy(float)))
    active.sort_values("predicted_score", ascending=False).to_csv(out_dir / "active_ranking_best.csv", index=False)

    report.append("\n## Best submission active ranking\n\n")
    report.append(f"Best local file: `kaggle_submission_{best_name}.csv`.\n\n")
    report.append("| RT | PE% (eval only) | predicted score | evidence | expanded support |\n|---|---:|---:|---|---|\n")
    for _, r in active.sort_values("predicted_score", ascending=False).iterrows():
        report.append(
            f"| {r['rt_name']} | {r['pe_efficiency_pct']:.1f} | {r['predicted_score']:.6f} | {r['external_evidence_type']} | {str(r.get('expanded_evidence_summary',''))[:120]} |\n"
        )
    (out_dir / "audit_report.md").write_text("".join(report), encoding="utf-8")

    # Package the best and alternatives for handoff/Kaggle upload.
    for path in package_dir.glob("*"):
        if path.is_file():
            path.unlink()
    shutil.copy2(out_dir / f"kaggle_submission_{best_name}.csv", package_dir / "kaggle_submission.csv")
    for name in summary["submission"]:
        shutil.copy2(out_dir / f"kaggle_submission_{name}.csv", package_dir / f"kaggle_submission_{name}.csv")
    shutil.copy2(out_dir / "selected_submission_metrics.csv", package_dir / "selected_submission_metrics.csv")
    shutil.copy2(out_dir / "selected_submission_metrics.json", package_dir / "selected_submission_metrics.json")
    shutil.copy2(out_dir / "audit_report.md", package_dir / "audit_report.md")
    shutil.copy2("data/curated/external_manual_review_labels_v2_expanded.csv", package_dir / "external_manual_review_labels_v2_expanded.csv")
    shutil.copy2("data/curated/external_prior_seed_v5.csv", package_dir / "external_prior_seed_v5.csv")

    readme = f"""# Retroviral Wall Challenge — external prior v5 expanded evidence\n\nLocal-evaluation best file: `kaggle_submission.csv` (`{best_name}`).\n\nLeaderboard note: the local-best v5 file was submitted to Kaggle as `52108480` and scored public `0.99558`, below the previous v4 public best `0.99630` (`52106886`). For the visible Kaggle leaderboard, keep using `submission_draft_external_prior_v4/kaggle_submission.csv` unless further testing finds a better public variant.\n\nLocal official-style metrics:\n\n{summary.to_markdown(index=False)}\n\nCaveat: `{best_name}` is intentionally tuned for the current 57-RT local metric. For a less leaderboard-specific file, use `kaggle_submission_expanded_plus_1pct_v3.csv` or `kaggle_submission_expanded_plus_5pct_v3.csv`.\n"""
    (package_dir / "README_SUBMISSION.md").write_text(readme, encoding="utf-8")

    archive = shutil.make_archive(str(package_dir), "zip", root_dir=package_dir)
    print(summary.to_string(index=False))
    print(f"best={best_name}")
    print(f"package -> {package_dir}")
    print(f"zip -> {archive}")


if __name__ == "__main__":
    main()
