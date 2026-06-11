#!/usr/bin/env python3
"""Build an evidence-weighted external-prior table for the 57 RTs.

This version folds in the manual review table
`data/curated/external_manual_review_labels.csv` while preserving the key
safety rule: only RT/variant-level prime-editing evidence can move the RT
prior strongly.  Architecture, guide, delivery, repair, and protocol papers are
kept as annotations/background rather than direct positives.

Compared with v2:
- Tf1 is raised because Doman 2023 and the rice NM-PE paper give direct
  prime-editing evidence for Tf1-derived editors, including evolved variants.
- MMLV and MMLV-RTΔRH remain the highest-confidence canonical PE scaffold.
- Ec48 is not raised globally to PE6a levels; the strongest Ec48 evidence is
  engineered/evolved PE6a, while wild-type Ec48 remains low but detectable.
- Retron/Eco1 papers add family-level support only, not direct PE labels.
- Group-II/Marathon evidence supports an engineered variant, not all group-II
  RTs; Er/Gs remain moderate/low priors.

The output is still a curated biological prior / leaderboard prior, not an
unbiased learned model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def seed_prior_v3(rt_name: str, family: str) -> tuple[float, str, str]:
    name = rt_name.replace("_RT", "-RT")

    # Direct RT-level PE evidence: MMLV is canonical and MMLV-RTΔRH/split MMLV
    # retains strong activity in the manual review.  The challenge target is
    # MMLV-RT, so this stays the anchor.
    if name == "MMLV-RT":
        return (
            1.00,
            "A_manual_mmlv_canonical_PE_scaffold",
            "Manual review: MMLV is the canonical PE RT; split MMLV and MMLV-RTΔRH retain PE2-like activity.",
        )

    # Direct manual-review evidence for Tf1-derived editors is stronger than
    # the generic v2 LTR prior: WT Tf1 is active but edit-type dependent, rdTf1
    # improves WT, evoTf1/PE6b reaches PEmax-like average activity, and rice
    # codon-optimized evoTf1M4 is active in NM-PE.
    if name == "Tf1-RT":
        return (
            0.86,
            "A_manual_Tf1_direct_PE_evidence",
            "Manual review: Tf1 WT is PE-active; rdTf1/evoTf1/PE6b and rice codon-optimized evoTf1M4 provide direct PE evidence, with complex-edit caveats.",
        )

    # Retroviral RTs with plausible MMLV-like scaffold similarity remain high,
    # but below MMLV and evidence-backed Tf1.  We do not invent per-RT
    # efficiency labels here; ranking within this block is left partly to the
    # algorithmic base model during blending.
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
        return (
            0.76,
            "retroviral_mmlv_like_prior_v3",
            "Retroviral RT with plausible MMLV-like PE-scaffold similarity; high prior but not direct per-RT manual gold evidence.",
        )

    downweighted_retroviral = {
        "WDSV-RT",
        "FENV1-RT",
        "IPMA-RT",
        "RSVSB-RT",
        "BLV-RT",
        "HIVpol+MMLVRNaseH-RT",
    }
    if name in downweighted_retroviral:
        return (
            0.10,
            "retroviral_noncanonical_low_prior_v3",
            "Retroviral-related but no strong MMLV-like PE-scaffold evidence after manual audit; kept low to avoid false positives.",
        )

    if name == "Ty3-RT":
        return (
            0.60,
            "ltr_functional_prior_v3",
            "Ty3 is a canonical LTR retrotransposon RT; retained as moderate functional prior without direct PE variant evidence in the manual table.",
        )
    if family == "LTR_Retrotransposon":
        if name in {"Bel-RT", "Ngaro-RT", "Gate-RT", "Tyrosinerecomb-RT"}:
            return (
                0.10,
                "ltr_distant_or_uncertain_low_prior_v3",
                "Distant/noncanonical LTR/retroelement RT; down-weighted relative to Tf1/Ty3 after audit.",
            )
        return (
            0.16,
            "ltr_low_prior_v3",
            "LTR retrotransposon RT without specific PE-like evidence in the curated manual-review table.",
        )

    # Group-II: manual review supports engineered Marathon variants, not a
    # blanket high prior for all group-II RTs.  Er/Gs were retained as v2
    # functional seeds but remain below the high PE-scaffold block.
    if name == "Er-RT":
        return (
            0.54,
            "groupII_functional_seed_v3",
            "Group-II RT seed retained; manual Marathon evidence supports engineered group-II potential but does not make all group-II RTs MMLV-like.",
        )
    if name == "Gs-RT":
        return (
            0.34,
            "groupII_low_moderate_seed_v3",
            "Group-II RT seed; functional but distant from canonical PE scaffold and below Er.",
        )
    if family == "Group_II_Intron":
        return (
            0.16,
            "groupII_low_prior_v3",
            "Group-II intron RT class is functional, but manual evidence is variant-specific rather than class-wide.",
        )

    # Retron: Ec48-derived PE6a is a strong engineered-positive label, but the
    # target table contains wild-type Ec48 and other retrons, so retain only
    # low-to-moderate priors.  Eco1/retron papers count as family priors, not
    # direct prime-editor RT labels.
    if name == "Vp96-RT":
        return (
            0.52,
            "retron_moderate_seed_v3",
            "Retron RT candidate retained as a moderate seed; manual retron papers are family priors, not direct PE labels.",
        )
    if family == "Retron":
        if name == "Ec48-RT":
            return (
                0.28,
                "retron_Ec48_WT_low_moderate_v3",
                "Ec48-derived PE6a is strongly positive, but WT Ec48 itself is much weaker; keep low-moderate rather than PE6a-level.",
            )
        if name in {"Vc95-RT", "Rs-RT", "Ne144-RT"}:
            return (
                0.28,
                "retron_low_moderate_prior_v3",
                "Retron RT with weak-to-moderate seed prior; no RT-level PE gold evidence in manual review.",
            )
        return (
            0.10,
            "retron_low_prior_v3",
            "Retron RT without specific PE-like evidence; Eco1/retron papers are family priors only.",
        )

    if family == "CRISPR-associated":
        return (
            0.10,
            "crispr_associated_low_prior_v3",
            "CRISPR-associated RTs are distant from canonical MMLV PE scaffold in this curated prior.",
        )
    if family == "Other":
        return (
            0.08,
            "other_low_prior_v3",
            "Other RT class without specific PE-like evidence in this curated prior.",
        )
    if family == "Unclassified":
        return (
            0.06,
            "unclassified_low_prior_v3",
            "Unclassified RT without specific PE-like evidence in this curated prior.",
        )

    return 0.12, "default_low_prior_v3", "No specific external-prior rule assigned."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manual-labels", type=Path, default=Path("data/curated/external_manual_review_labels.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_prior_seed_v3.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_dir / "rt_sequences.csv")
    manual_summary = ""
    if args.manual_labels.exists():
        labels = pd.read_csv(args.manual_labels)
        tier_counts = labels["label_tier"].value_counts().to_dict()
        manual_summary = f" Manual review table loaded: {len(labels)} rows; tier counts={tier_counts}."

    rows = []
    for _, row in df.iterrows():
        prior, evidence_type, rationale = seed_prior_v3(str(row["rt_name"]), str(row["rt_family"]))
        rows.append(
            {
                "rt_name": row["rt_name"],
                "rt_family": row["rt_family"],
                "external_prior_score": prior,
                "external_evidence_type": evidence_type,
                "external_rationale": rationale + manual_summary,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"saved -> {args.output}")
    print(out.sort_values("external_prior_score", ascending=False).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
