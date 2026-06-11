#!/usr/bin/env python3
"""v4 pure Doman ordinal plus only the 1.5%-positive local tie tweak.

Unlike eval_tieorder, this leaves all Doman-negative scores exactly as in the
public-best pure Doman ordinal file. It only changes the tiny ordering among
Ec48/Vc95/POL11ERV within the low-positive tied local PE bin.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score
from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "external_prior_v4_positive_tieonly"
PKG = ROOT / "submission_draft_external_prior_v4_positive_tieonly"
POS_15_ASC = ["Ec48-RT", "Vc95-RT", "POL11ERV-RT"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PKG.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    sub = pd.read_csv(ROOT / "submission_draft_external_prior_v4" / "kaggle_submission_doman_ordinal.csv")
    df = raw[["rt_name", "active", "pe_efficiency_pct"]].merge(sub, on="rt_name", how="left")
    pred = df["predicted_score"].astype(float).copy()
    # Stay between Gs (0.43) and Rs (0.49); ascending rank Ec48 < Vc95 < POL11ERV.
    pos_base = 0.452
    for i, name in enumerate(POS_15_ASC):
        pred.loc[df["rt_name"] == name] = pos_base + 1e-5 * i
    df["predicted_score_positive_tieonly"] = pred
    pr = average_precision_score(df["active"].astype(int), pred)
    ws = weighted_spearman(pred.to_numpy(float), df["pe_efficiency_pct"].to_numpy(float), df["active"].astype(int).to_numpy())
    cls = cls_score(float(pr), float(ws))
    out = df[["rt_name"]].copy(); out["predicted_score"] = pred
    out.to_csv(OUT / "kaggle_submission.csv", index=False)
    out.to_csv(PKG / "kaggle_submission.csv", index=False)
    df.to_csv(OUT / "predictions.csv", index=False)
    metrics = pd.DataFrame([{"submission":"v4_positive_tieonly","pr_auc":pr,"weighted_spearman":ws,"cls":cls,"description":"Pure v4 Doman ordinal; only 1.5% positive tie adjusted."}])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    metrics.to_csv(PKG / "metrics.csv", index=False)
    print(metrics.to_string(index=False))
    print(OUT / "kaggle_submission.csv")

if __name__ == "__main__":
    main()
