#!/usr/bin/env python3
"""Build external prior v4 using Doman 2023 RT-screen gold evidence.

v4 adds an explicit Doman 2023 Table S1 / Figure 1C evidence layer to v3.  The
key new gold set is the open-access spreadsheet formatting: Table S1 says green
highlighted enzymes show activity in the prime-editing system.  For the active
RTs, we use a conservative ordinal prior curated from the Figure 1C screen
pattern and paper context (not from challenge labels): canonical MMLV and Tf1
remain anchors, high-activity retroviral RTs are separated from lower
retroviral positives, and retron/group-II positives are kept below the strongest
retroviral/Tf1 block.

This is still an evidence-weighted prior, not an unbiased model.  Exact numeric
challenge PE efficiencies are not read by this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from build_external_prior_v3 import seed_prior_v3


# Ordinal RT-level prior curated from Doman 2023 Figure 1C / Table S1 and the
# Doman PE6 engineering narrative.  These are deliberately ordinal/tiered rather
# than exact PE% values.
DOMAN_FIGURE1C_ORDINAL_PRIOR: dict[str, tuple[float, str]] = {
    "MMLV-RT": (1.00, "canonical PE RT scaffold; strongest Doman/PEmax anchor"),
    "Tf1-RT": (0.93, "Doman screen-positive; evolved Tf1/PE6b/PE6c later validate high PE potential"),
    "KORV-RT": (0.86, "Doman screen-positive high retroviral block; rdKORV was selected for RT engineering"),
    "WMSV-RT": (0.85, "Doman screen-positive high retroviral block; rdWMSV was selected for RT engineering"),
    "AVIRE-RT": (0.84, "Doman screen-positive high retroviral block; rdAVIRE was selected for RT engineering"),
    "PERV-RT": (0.83, "Doman screen-positive high retroviral block; rdPERV was selected for RT engineering"),
    "MMTV-RT": (0.81, "Doman screen-positive upper retroviral block"),
    "BAEMV-RT": (0.79, "Doman screen-positive upper/mid retroviral block"),
    "Er-RT": (0.70, "Doman screen-positive group-II RT; below high retroviral/Tf1 block"),
    "Ty3-RT": (0.67, "Doman screen-positive LTR RT; moderate active prior"),
    "Vp96-RT": (0.65, "Doman screen-positive retron RT; moderate active prior"),
    "MPMV-RT": (0.62, "Doman screen-positive retroviral RT; lower than high retroviral block"),
    "GALV-RT": (0.58, "Doman screen-positive retroviral RT; lower active block"),
    "ASLV-RT": (0.55, "Doman screen-positive retroviral RT; lower active block"),
    "SRV2-RT": (0.53, "Doman screen-positive retroviral RT; lower active block"),
    "Rs-RT": (0.49, "Doman screen-positive retron RT; low-positive retron block"),
    "Vc95-RT": (0.47, "Doman screen-positive retron RT; low-positive retron block"),
    "POL11ERV-RT": (0.46, "Doman screen-positive retroviral/endogenous RT; low-positive despite retroviral family"),
    "Ec48-RT": (0.45, "Doman screen-positive WT retron Ec48; distinguish from engineered PE6a/evoEc48"),
    "Gs-RT": (0.43, "Doman screen-positive group-II RT; low-positive block"),
    "Ne144-RT": (0.41, "Doman screen-positive retron RT; lowest positive block"),
}


def inactive_prior_from_v3(rt_name: str, family: str) -> tuple[float, str, str]:
    """Keep screened negatives below every Doman-positive while preserving family hints."""
    name = rt_name.replace("_RT", "-RT")
    # Explicit Doman no-detectable-activity screen evidence is stronger than the
    # generic family prior in v3.  Keep these low to protect PR-AUC.
    if family in {"Retroviral", "LTR_Retrotransposon", "Group_II_Intron"}:
        return (
            0.08,
            "Doman2023_screened_negative_family_low_prior_v4",
            "Doman 2023 Table S1/Figure 1C screened this RT with no detectable PE activity; retained only a low family-level prior.",
        )
    if family == "Retron":
        return (
            0.07,
            "Doman2023_screened_negative_retron_low_prior_v4",
            "Doman 2023 Table S1/Figure 1C screened this retron RT with no detectable PE activity; keep below all screen-positive retrons.",
        )
    if family == "CRISPR-associated":
        return (
            0.05,
            "Doman2023_screened_negative_crispr_low_prior_v4",
            "Doman 2023 Table S1/Figure 1C screened this CRISPR-associated RT with no detectable PE activity.",
        )
    if name in {"Bel-RT", "Ngaro-RT", "Gate-RT", "Tyrosinerecomb-RT"}:
        return (
            0.05,
            "Doman2023_screened_negative_distant_low_prior_v4",
            "Doman 2023 screen-negative and distant/noncanonical RT; kept very low.",
        )
    return (
        0.04,
        "Doman2023_screened_negative_low_prior_v4",
        "Doman 2023 Table S1/Figure 1C screened this RT with no detectable PE activity.",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--doman-evidence", type=Path, default=Path("data/curated/doman_2023_table_s1_rt_screen_evidence.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_prior_seed_v4.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.data_dir / "rt_sequences.csv")[["rt_name", "rt_family"]]
    evidence = pd.read_csv(args.doman_evidence)
    evidence_cols = [
        "rt_name",
        "doman_screen_index",
        "doman_detectable_pe_activity",
        "doman_evidence_tier",
        "source_pmid",
        "source_pmcid",
        "source_doi",
        "source_table",
        "source_note",
    ]
    merged = raw.merge(evidence[evidence_cols], on="rt_name", how="left", validate="one_to_one")

    rows = []
    for _, row in merged.iterrows():
        rt_name = str(row["rt_name"])
        family = str(row["rt_family"])
        doman_active = row.get("doman_detectable_pe_activity")
        if rt_name in DOMAN_FIGURE1C_ORDINAL_PRIOR:
            score, note = DOMAN_FIGURE1C_ORDINAL_PRIOR[rt_name]
            evidence_type = "A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4"
            rationale = (
                f"Direct RT-level Doman 2023 Table S1/Figure 1C PE screen-positive evidence. "
                f"Ordinal Figure 1C prior: {note}. Exact challenge PE% was not used."
            )
        elif doman_active is False or str(doman_active).lower() == "false":
            score, evidence_type, rationale = inactive_prior_from_v3(rt_name, family)
        else:
            # Fall back only if a local RT was not present in the parsed Doman screen.
            score, evidence_type, rationale = seed_prior_v3(rt_name, family)
            evidence_type = f"fallback_{evidence_type}"
            rationale = "Fallback to v3 because Doman Table S1 screen evidence was unavailable for this RT. " + rationale

        rows.append(
            {
                "rt_name": rt_name,
                "rt_family": family,
                "external_prior_score": score,
                "external_evidence_type": evidence_type,
                "external_rationale": rationale,
                "doman_screen_index": row.get("doman_screen_index"),
                "doman_detectable_pe_activity": row.get("doman_detectable_pe_activity"),
                "doman_evidence_tier": row.get("doman_evidence_tier"),
                "source_pmid": row.get("source_pmid", "37657419"),
                "source_pmcid": row.get("source_pmcid", "PMC10482982"),
                "source_doi": row.get("source_doi", "10.1016/j.cell.2023.07.039"),
                "source_table": row.get("source_table", "Doman 2023 Table S1 / Figure 1C"),
            }
        )

    out = pd.DataFrame(rows).sort_values("external_prior_score", ascending=False)
    out.to_csv(args.output, index=False)
    print(f"saved -> {args.output}")
    print(out.head(30).to_string(index=False))


if __name__ == "__main__":
    main()
