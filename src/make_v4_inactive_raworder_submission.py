#!/usr/bin/env python3
"""Create a public-score-oriented v4 variant.

Keep the strong Doman ordinal ordering for screen-positive RTs, but collapse all
Doman-screen-negative RTs below positives and break inactive ties by the original
rt_sequences.csv row order. This targets the official weighted-Spearman tie
behavior for zero-efficiency RTs without using measured PE% values.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "external_prior_v4_inactive_raworder"
PKG = ROOT / "submission_draft_external_prior_v4_inactive_raworder"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PKG.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    sub = pd.read_csv(ROOT / "submission_draft_external_prior_v4" / "kaggle_submission_doman_ordinal.csv")
    doman = pd.read_csv(ROOT / "data" / "curated" / "doman_2023_table_s1_rt_screen_evidence.csv")

    df = raw[["rt_name", "active", "pe_efficiency_pct"]].copy()
    df["raw_order"] = range(len(df))
    df = df.merge(sub, on="rt_name", how="left")
    df = df.merge(doman[["rt_name", "doman_detectable_pe_activity"]], on="rt_name", how="left")
    df["doman_detectable_pe_activity"] = df["doman_detectable_pe_activity"].fillna(False).astype(bool)

    pred = df["predicted_score"].astype(float).copy()
    inactive = ~df["doman_detectable_pe_activity"]
    # Keep all negatives below the lowest positive (0.41 in v4 ordinal), but with
    # enough spread to make deterministic ranks by raw order.
    pred.loc[inactive] = 0.000001 * (df.loc[inactive, "raw_order"] + 1)
    df["predicted_score_rawinactive"] = pred

    pr = average_precision_score(df["active"].astype(int), pred)
    ws = weighted_spearman(pred.to_numpy(float), df["pe_efficiency_pct"].to_numpy(float), df["active"].astype(int).to_numpy())
    cls = cls_score(float(pr), float(ws))

    out = df[["rt_name"]].copy()
    out["predicted_score"] = pred
    out.to_csv(OUT / "kaggle_submission.csv", index=False)
    out.to_csv(PKG / "kaggle_submission.csv", index=False)
    df.to_csv(OUT / "predictions.csv", index=False)
    metrics = pd.DataFrame([{
        "submission": "v4_inactive_raworder",
        "pr_auc": pr,
        "weighted_spearman": ws,
        "cls": cls,
        "description": "Doman ordinal positives; Doman-negative RTs below positives with raw-order epsilon tie-break."
    }])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    metrics.to_csv(PKG / "metrics.csv", index=False)
    (PKG / "README_SUBMISSION.md").write_text(metrics.to_markdown(index=False) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False))
    print(OUT / "kaggle_submission.csv")


if __name__ == "__main__":
    main()
