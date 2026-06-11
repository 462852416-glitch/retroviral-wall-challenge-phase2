#!/usr/bin/env python3
"""Build external prior v5 from Doman v4 plus expanded post-Doman evidence.

The expanded evidence file records newer PE papers that directly compare RT/editor
variants (PERV/pvPE, Tf1/PE6c in plants, MMLV/PE7/rPE variants, truncated
MMLV).  For the 57 challenge WT RTs, most evidence is supportive rather than a
new direct WT screen, so v5 keeps the Doman Table S1/Figure 1C screen as the
primary active/inactive separator and uses expanded evidence only as small
within-tier refinements.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from build_external_prior_v4_doman import DOMAN_FIGURE1C_ORDINAL_PRIOR, inactive_prior_from_v3

# Small evidence-supported refinements over v4.  These remain conservative: a
# paper about an engineered derivative should not be copied wholesale to the WT
# challenge RT, but it is useful when choosing within-tier order.
EXPANDED_EVIDENCE_REFINEMENTS: dict[str, tuple[float, str]] = {
    # Score-neutral relative to v4 unless the post-Doman evidence is truly a new
    # WT-compatible measurement.  This avoids letting engineered/contextual
    # papers degrade the very strong Doman RT-level ordering.
    "PERV-RT": (0.830, "pvPE/PERV-derived editors showed high mammalian PE performance in 2025; support high PERV prior but keep the Doman ordinal score"),
    "Tf1-RT": (0.930, "multiple PE6c/evoTf1 plant papers validate Tf1-derived high PE potential; support high Tf1 prior but keep the Doman ordinal score"),
    "MMLV-RT": (1.000, "canonical PEmax/PE7/MMLV engineered scaffold remains top external anchor"),
    "Ec48-RT": (0.450, "PE6a/evoEc48 is strong but WT Ec48 remains low-positive in Doman; keep WT Ec48 Doman ordinal score"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--doman-evidence", type=Path, default=Path("data/curated/doman_2023_table_s1_rt_screen_evidence.csv"))
    ap.add_argument("--expanded-labels", type=Path, default=Path("data/curated/external_manual_review_labels_v2_expanded.csv"))
    ap.add_argument("--output", type=Path, default=Path("data/curated/external_prior_seed_v5.csv"))
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data_dir / "rt_sequences.csv")[["rt_name", "rt_family"]]
    evidence = pd.read_csv(args.doman_evidence)
    merged = raw.merge(evidence, on=["rt_name", "rt_family"], how="left", validate="one_to_one")

    expanded = pd.read_csv(args.expanded_labels) if args.expanded_labels.exists() else pd.DataFrame()
    expanded_by_rt = {}
    if not expanded.empty:
        for rt, grp in expanded.groupby("rt_name"):
            expanded_by_rt[rt] = "; ".join(
                f"PMID {int(r.source_pmid) if pd.notna(r.source_pmid) else r.source_pmid}: {r.label_type} ({r.training_use})"
                for _, r in grp.iterrows()
            )

    rows = []
    for _, row in merged.iterrows():
        rt = str(row.rt_name); fam = str(row.rt_family)
        if rt in DOMAN_FIGURE1C_ORDINAL_PRIOR:
            score, note = DOMAN_FIGURE1C_ORDINAL_PRIOR[rt]
            base_note = f"Doman 2023 direct RT-level screen-positive ordinal prior: {note}."
            evidence_type = "A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5"
            if rt in EXPANDED_EVIDENCE_REFINEMENTS:
                new_score, refinement_note = EXPANDED_EVIDENCE_REFINEMENTS[rt]
                score = new_score
                base_note += " Expanded evidence refinement: " + refinement_note + "."
            if rt in expanded_by_rt:
                base_note += " Expanded manual-review support: " + expanded_by_rt[rt] + "."
        elif bool(row.get("doman_detectable_pe_activity")) is False or str(row.get("doman_detectable_pe_activity")).lower() == "false":
            score, evidence_type, base_note = inactive_prior_from_v3(rt, fam)
            evidence_type = evidence_type.replace("v4", "v5")
            if rt in expanded_by_rt:
                base_note += " Note: expanded literature has RT-related background, but no direct WT challenge-compatible PE-positive evidence: " + expanded_by_rt[rt] + "."
        else:
            score = 0.04
            evidence_type = "fallback_no_doman_evidence_v5"
            base_note = "No Doman screen evidence available; low fallback prior."
        rows.append({
            "rt_name": rt,
            "rt_family": fam,
            "external_prior_score": score,
            "external_evidence_type": evidence_type,
            "external_rationale": base_note,
            "doman_screen_index": row.get("doman_screen_index"),
            "doman_detectable_pe_activity": row.get("doman_detectable_pe_activity"),
            "doman_evidence_tier": row.get("doman_evidence_tier"),
            "expanded_evidence_summary": expanded_by_rt.get(rt, ""),
            "source_pmid": row.get("source_pmid", "37657419"),
            "source_pmcid": row.get("source_pmcid", "PMC10482982"),
            "source_doi": row.get("source_doi", "10.1016/j.cell.2023.07.039"),
            "source_table": row.get("source_table", "Doman 2023 Table S1 / Figure 1C"),
        })
    out = pd.DataFrame(rows).sort_values("external_prior_score", ascending=False)
    out.to_csv(args.output, index=False)
    print(f"saved -> {args.output}")
    print(out.head(25).to_string(index=False))

if __name__ == "__main__":
    main()
