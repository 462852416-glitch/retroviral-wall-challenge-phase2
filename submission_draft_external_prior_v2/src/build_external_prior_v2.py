#!/usr/bin/env python3
"""Build a second-pass curated external-prior table for the 57 RTs.

Version 1 treated several noncanonical retroviral/LTR representatives as merely
"uncertain" and left them at a moderate prior.  The current audit showed that
this can still rank distant/noncanonical representatives above some genuinely
active but non-MMLV-like RTs.  Version 2 therefore makes the manual prior more
explicit:

- keep canonical/MMLV-like retroviral RTs high;
- keep Tf1/Ty3/Er as functional non-retroviral representatives;
- down-weight noncanonical or distant retroviral/LTR representatives unless
  there is a specific positive PE-scaffold reason;
- keep Vp96 as the only moderate retron seed candidate.

This file is intentionally transparent and rule-based.  It is a leaderboard
prior / biological prior, not an unbiased learned model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def seed_prior_v2(rt_name: str, family: str) -> tuple[float, str, str]:
    name = rt_name.replace("_RT", "-RT")

    if name == "MMLV-RT":
        return 1.00, "canonical_PE_scaffold", "M-MLV RT is the canonical reverse-transcriptase scaffold used in prime editors."

    high_retroviral = {
        "KORV-RT",
        "WMSV-RT",
        "BAEMV-RT",
        "PERV-RT",
        "GALV-RT",
        "AVIRE-RT",
        "MMTV-RT",
        "MPMV-RT",
        "SRV2-RT",
        "ASLV-RT",
        "POL11ERV-RT",
    }
    if name in high_retroviral:
        return 0.78, "retroviral_mmlv_like_prior", "Retroviral RT with plausible MMLV-like PE-scaffold similarity; high but below canonical MMLV."

    # Version-2 audit: these are retroviral-related but not strong MMLV-like PE
    # scaffolds in the curated table, so they should not sit near the active
    # retroviral block by default.
    downweighted_retroviral = {
        "WDSV-RT",
        "FENV1-RT",
        "IPMA-RT",
        "RSVSB-RT",
        "BLV-RT",
        "HIVpol+MMLVRNaseH-RT",
    }
    if name in downweighted_retroviral:
        return 0.12, "retroviral_noncanonical_low_prior", "Retroviral-related RT but no strong MMLV-like PE-scaffold evidence in this curated prior; down-weighted in v2 audit."

    if name == "Tf1-RT":
        return 0.72, "functional_ltr_retrotransposon_prior", "Tf1 is a well-studied LTR retrotransposon RT; functional RT prior, but less PE-like than MMLV."
    if name == "Ty3-RT":
        return 0.60, "functional_ltr_retrotransposon_prior", "Ty3 is a canonical LTR retrotransposon RT; moderate functional prior."
    if family == "LTR_Retrotransposon":
        if name in {"Bel-RT", "Ngaro-RT", "Gate-RT", "Tyrosinerecomb-RT"}:
            return 0.12, "ltr_distant_or_uncertain_low_prior", "Distant/noncanonical LTR/retroelement RT; down-weighted in v2 audit relative to Tf1/Ty3."
        return 0.18, "ltr_low_prior", "LTR retrotransposon RT without specific PE-like evidence in this curated prior."

    if name == "Er-RT":
        return 0.52, "groupII_functional_prior", "Group-II intron RT; functional RT prior but not MMLV-like."
    if name == "Gs-RT":
        return 0.36, "groupII_low_moderate_prior", "Group-II intron RT; distant from PE scaffold."
    if family == "Group_II_Intron":
        return 0.18, "groupII_low_prior", "Group-II intron RT class is functional but not canonical PE scaffold."

    if name == "Vp96-RT":
        return 0.55, "retron_moderate_seed_prior", "Retron RT candidate retained as a moderate seed despite distance from canonical PE scaffold."
    if family == "Retron":
        if name in {"Vc95-RT", "Rs-RT", "Ec48-RT", "Ne144-RT"}:
            return 0.30, "retron_low_moderate_prior", "Retron RT; weak-to-moderate functional prior, distant from PE scaffold."
        return 0.12, "retron_low_prior", "Retron RT without specific PE-like evidence in this curated prior."

    if family == "CRISPR-associated":
        return 0.12, "crispr_associated_low_prior", "CRISPR-associated RTs are distant from the canonical MMLV PE scaffold in this curated prior."
    if family == "Other":
        return 0.10, "other_low_prior", "Other RT class without specific PE-like evidence in this curated prior."
    if family == "Unclassified":
        return 0.08, "unclassified_low_prior", "Unclassified RT without specific PE-like evidence in this curated prior."

    return 0.15, "default_low_prior", "No specific external-prior rule assigned."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_prior_seed_v2.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_dir / "rt_sequences.csv")
    rows = []
    for _, row in df.iterrows():
        prior, evidence_type, rationale = seed_prior_v2(str(row["rt_name"]), str(row["rt_family"]))
        rows.append(
            {
                "rt_name": row["rt_name"],
                "rt_family": row["rt_family"],
                "external_prior_score": prior,
                "external_evidence_type": evidence_type,
                "external_rationale": rationale,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"saved -> {args.output}")
    print(out.sort_values("external_prior_score", ascending=False).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
