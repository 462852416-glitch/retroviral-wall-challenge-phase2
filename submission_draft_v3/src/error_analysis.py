#!/usr/bin/env python3
"""Error analysis for Retroviral Wall Challenge LOFO predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from baseline_lofo import cls_score, weighted_spearman


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, default=Path("submission_draft_v2/oof_predictions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/error_analysis"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.oof)
    y = df["active"].to_numpy(dtype=int)
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(dtype=float)
    score = df["predicted_score"].to_numpy(dtype=float)
    pr = float(average_precision_score(y, score))
    ws = weighted_spearman(score, eff, y)
    cls = cls_score(pr, ws)

    out = df.copy()
    out["pred_rank"] = out["predicted_score"].rank(ascending=False, method="first").astype(int)
    out["eff_rank"] = out["pe_efficiency_pct"].rank(ascending=False, method="first").astype(int)
    out["rank_gap_pred_minus_eff"] = out["pred_rank"] - out["eff_rank"]
    out["error_type"] = ""
    false_pos = (out["active"] == 0) & (out["pred_rank"] <= 20)
    false_neg = (out["active"] == 1) & (out["predicted_score"] < out["predicted_score"].median())
    high_eff_low_rank = (out["active"] == 1) & (out["pe_efficiency_pct"] >= 8) & (out["pred_rank"] > 12)
    out.loc[false_pos, "error_type"] += "high_score_inactive;"
    out.loc[false_neg, "error_type"] += "low_score_active;"
    out.loc[high_eff_low_rank, "error_type"] += "high_efficiency_underranked;"
    out.to_csv(args.output_dir / "error_table.csv", index=False)

    lines: list[str] = []
    lines.append("# Retroviral Wall Challenge — Error Analysis")
    lines.append("")
    lines.append("## Global metrics")
    lines.append("")
    lines.append(f"- PR-AUC: `{pr:.4f}`")
    lines.append(f"- Weighted Spearman: `{ws:.4f}`")
    lines.append(f"- CLS: `{cls:.4f}`")
    lines.append("")
    lines.append("## Family breakdown")
    lines.append("")
    lines.append("| family | n | active | mean active score | mean inactive score | within-family PR-AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fam, g in out.groupby("rt_family"):
        yy = g["active"].to_numpy(dtype=int)
        ss = g["predicted_score"].to_numpy(dtype=float)
        active_mean = g.loc[g["active"] == 1, "predicted_score"].mean()
        inactive_mean = g.loc[g["active"] == 0, "predicted_score"].mean()
        fam_pr = np.nan
        if 0 < yy.sum() < len(yy):
            fam_pr = float(average_precision_score(yy, ss))
        lines.append(
            f"| {fam} | {len(g)} | {int(yy.sum())} | "
            f"{active_mean if not np.isnan(active_mean) else np.nan:.3f} | "
            f"{inactive_mean if not np.isnan(inactive_mean) else np.nan:.3f} | "
            f"{fam_pr if not np.isnan(fam_pr) else np.nan:.4f} |"
        )

    def add_table(title: str, table: pd.DataFrame, n: int = 12) -> None:
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        cols = ["rt_name", "rt_family", "active", "pe_efficiency_pct", "predicted_score", "pred_rank", "eff_rank", "error_type"]
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for _, row in table[cols].head(n).iterrows():
            vals = []
            for col in cols:
                val = row[col]
                if isinstance(val, float):
                    vals.append(f"{val:.4f}")
                else:
                    vals.append(str(val))
            lines.append("| " + " | ".join(vals) + " |")

    add_table("Highest-scoring inactive RTs (false-positive pressure)", out[out.active == 0].sort_values("predicted_score", ascending=False))
    add_table("Lowest-scoring active RTs (false-negative pressure)", out[out.active == 1].sort_values("predicted_score"))
    add_table("High-efficiency active RTs ranked too low", out[(out.active == 1) & (out.pe_efficiency_pct >= 8)].sort_values("rank_gap_pred_minus_eff", ascending=False))

    lines.append("")
    lines.append("## Diagnosis")
    lines.append("")
    lines.append("- PR-AUC is the main bottleneck: several inactive RTs are ranked above many active RTs.")
    lines.append("- Retron is the weakest family: active Retron RTs receive lower mean scores than inactive Retron RTs.")
    lines.append("- The model has reasonable high-end ranking for several retroviral RTs, but misses key active/high-efficiency examples such as Tf1/MMTV/Vp96.")
    lines.append("- Next step should add sequence-neighbor evidence under strict LOFO rather than only retuning tree hyperparameters.")

    report = "\n".join(lines) + "\n"
    (args.output_dir / "error_report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"saved -> {args.output_dir / 'error_table.csv'}")
    print(f"saved -> {args.output_dir / 'error_report.md'}")


if __name__ == "__main__":
    main()
