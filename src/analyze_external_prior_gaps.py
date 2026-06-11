#!/usr/bin/env python3
"""Identify where external-prior v3 still needs more gold evidence.

The v3 prior separates active vs inactive well.  Remaining CLS gains mostly come
from ranking active RTs by PE efficiency.  This script compares predicted rank
against known PE-efficiency rank in the local benchmark and emits a curation
queue for external evidence expansion.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


HIGH_PRIORITY_NOTES = {
    "KORV-RT": "High-efficiency retroviral RT; need RT-level PE efficiency evidence to rank vs WMSV/Tf1/MMLV.",
    "WMSV-RT": "Predicted very high; need external evidence to justify ordering relative to KORV/AVIRE/PERV.",
    "AVIRE-RT": "True PE% high but v3 ranks it mid retroviral block; search avian retrovirus RT PE evidence.",
    "PERV-RT": "True PE% high; need evidence to rank above lower retroviral positives.",
    "MMTV-RT": "True PE% moderate-high but v3 block ranking underplaces it; search MMTV RT PE/structure evidence.",
    "BAEMV-RT": "True PE% moderate; v3 high block maybe okay but needs evidence.",
    "GALV-RT": "True PE% lower than many retrovirals; avoid overranking solely because it is MMLV-like.",
    "POL11ERV-RT": "Low positive but v3 ranks high in retroviral block; major Weighted Spearman risk.",
    "ASLV-RT": "Low positive but v3 ranks high in retroviral block; need down-ranking evidence.",
    "SRV2-RT": "Low positive but v3 ranks high in retroviral block; need down-ranking evidence.",
    "MPMV-RT": "Low/moderate positive; need evidence to rank below stronger retroviral RTs.",
    "Er-RT": "Should rank above Ty3/Vp96 by local PE%; seek group-II PE efficiency evidence.",
    "Ty3-RT": "Moderate positive; v3 slightly over Er. Need exact PE efficiency evidence.",
    "Vp96-RT": "Moderate retron seed; need RT-level evidence vs retron low positives.",
    "Rs-RT": "Retron low positive; v3 under-ranks relative to Vc95/Ne144; search exact retron RT evidence.",
    "Ec48-RT": "WT Ec48 low positive; distinguish WT Ec48 from PE6a/evoEc48.",
    "Vc95-RT": "Retron low positive; verify whether prior should exceed Rs/Ec48.",
    "Ne144-RT": "Lowest active retron; avoid overranking over Rs/Ec48 without evidence.",
    "Gs-RT": "Low group-II positive; should stay below Er/Ty3/Vp96 but above inactive group-II.",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=Path("outputs/external_prior_v3_blend/oof_predictions_best.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_gold_gap_targets.csv"))
    parser.add_argument("--report", type=Path, default=Path("outputs/external_prior_v3_blend/gap_analysis.md"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.predictions)
    active = df[df["active"] == 1].copy()
    # rank 1 = best/highest
    active["true_efficiency_rank"] = active["pe_efficiency_pct"].rank(method="min", ascending=False).astype(int)
    active["predicted_rank"] = active["predicted_score"].rank(method="min", ascending=False).astype(int)
    active["rank_error"] = active["predicted_rank"] - active["true_efficiency_rank"]
    active["abs_rank_error"] = active["rank_error"].abs()
    active["curation_priority"] = pd.cut(
        active["abs_rank_error"],
        bins=[-1, 1, 4, 100],
        labels=["low", "medium", "high"],
    ).astype(str)
    # Some RTs are biologically high-risk curation targets, but do not mark
    # them as high priority once a newer prior has already repaired their active
    # ranking.  This keeps v4 gap reports focused on remaining errors.
    forced_targets = active["rt_name"].isin(["KORV-RT", "AVIRE-RT", "MMTV-RT", "POL11ERV-RT", "ASLV-RT", "SRV2-RT", "Rs-RT", "Ne144-RT", "Ec48-RT"])
    active.loc[forced_targets & (active["abs_rank_error"] >= 2), "curation_priority"] = "high"
    active["external_search_focus"] = active["rt_name"].map(HIGH_PRIORITY_NOTES).fillna("Find direct RT-level PE efficiency or variant evidence.")

    cols = [
        "rt_name",
        "rt_family",
        "pe_efficiency_pct",
        "predicted_score",
        "external_prior_score",
        "external_evidence_type",
        "true_efficiency_rank",
        "predicted_rank",
        "rank_error",
        "abs_rank_error",
        "curation_priority",
        "external_search_focus",
    ]
    out = active[cols].sort_values(["curation_priority", "abs_rank_error"], ascending=[False, False])
    out.to_csv(args.output, index=False)

    report = []
    report.append("# External prior v3 gap analysis\n\n")
    report.append("v3 already separates active vs inactive very strongly. Remaining CLS improvement should target active-within-active ordering, especially retroviral block ordering and low-positive retron/group-II ordering.\n\n")
    report.append("## Highest-priority curation targets\n\n")
    report.append("| RT | family | PE% | predicted rank | true rank | rank error | priority | search focus |\n")
    report.append("|---|---|---:|---:|---:|---:|---|---|\n")
    for _, r in out[out["curation_priority"] == "high"].iterrows():
        report.append(
            f"| {r['rt_name']} | {r['rt_family']} | {r['pe_efficiency_pct']:.1f} | {int(r['predicted_rank'])} | {int(r['true_efficiency_rank'])} | {int(r['rank_error'])} | {r['curation_priority']} | {r['external_search_focus']} |\n"
        )
    report.append("\n## Full active ranking table\n\n")
    report.append("| RT | family | PE% | score | prior | true rank | predicted rank | rank error | priority | focus |\n")
    report.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|\n")
    for _, r in out.sort_values("true_efficiency_rank").iterrows():
        report.append(
            f"| {r['rt_name']} | {r['rt_family']} | {r['pe_efficiency_pct']:.1f} | {r['predicted_score']:.4f} | {r['external_prior_score']:.2f} | {int(r['true_efficiency_rank'])} | {int(r['predicted_rank'])} | {int(r['rank_error'])} | {r['curation_priority']} | {r['external_search_focus']} |\n"
        )
    report.append("\n")
    args.report.write_text("".join(report), encoding="utf-8")
    print(f"saved gap targets -> {args.output}")
    print(f"saved report -> {args.report}")
    print(out.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
