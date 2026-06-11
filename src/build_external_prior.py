#!/usr/bin/env python3
"""Build a transparent first-pass external-prior table for the 57 RTs.

This is intentionally separated from model training.  The table records a
human/biology prior and the rationale, so it is easy to audit or disable.

The current version is a seed prior, not a final literature review.  It encodes
conservative background facts:
- MMLV is the canonical prime-editing RT scaffold.
- Close mammalian/avian retroviral RTs get a higher PE-likeness prior.
- LTR retrotransposon and group-II-intron RTs get moderate priors only when
  they are canonical functional representatives.
- Retron RTs get a low-to-moderate prior: they can be functional RTs, but are
  generally distant from the MMLV-like PE scaffold and previous internal LOFO
  models consistently struggled with this family.
- CRISPR-associated/Other/Unclassified RTs get low priors unless a specific
  positive reason is added later.

Do not treat this as unbiased external ground truth.  It is a curated prior for
leaderboard experimentation and should be reported as such.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def seed_prior(rt_name: str, family: str) -> tuple[float, str, str]:
    name = rt_name.replace("_RT", "-RT")

    # Canonical prime editor RT scaffold.
    if name == "MMLV-RT":
        return 1.00, "canonical_PE_scaffold", "M-MLV RT is the canonical reverse-transcriptase scaffold used in prime editors."

    # Retroviral RTs that are close enough to the MMLV-like PE intuition to get
    # a high prior, without looking at the numeric label.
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
        return 0.78, "retroviral_mmlv_like_prior", "Retroviral RT with plausible PE-scaffold similarity; prior is below MMLV but above non-retroviral RTs."

    # Retroviral names that are plausible RTs but less PE-like / more uncertain.
    lower_retroviral = {
        "WDSV-RT",
        "FENV1-RT",
        "IPMA-RT",
        "RSVSB-RT",
        "BLV-RT",
        "HIVpol+MMLVRNaseH-RT",
    }
    if name in lower_retroviral:
        return 0.35, "retroviral_uncertain_or_noncanonical_prior", "Retroviral-related RT but no strong PE-scaffold prior in this seed table; down-weighted relative to MMLV-like retroviral homologs."

    # LTR retrotransposon representatives: functional RT class, but not the
    # standard prime-editor scaffold.  Tf1/Ty3 get a higher functional prior.
    if name == "Tf1-RT":
        return 0.72, "functional_ltr_retrotransposon_prior", "Tf1 is a well-studied LTR retrotransposon RT; functional RT prior, but less PE-like than MMLV."
    if name == "Ty3-RT":
        return 0.60, "functional_ltr_retrotransposon_prior", "Ty3 is a canonical LTR retrotransposon RT; moderate functional prior."
    if family == "LTR_Retrotransposon":
        if name in {"Bel-RT", "Ngaro-RT", "Gate-RT", "Tyrosinerecomb-RT"}:
            return 0.30, "ltr_distant_or_uncertain_prior", "LTR/retroelement RT but distant/noncanonical for PE; lower seed prior."
        return 0.22, "ltr_low_prior", "LTR retrotransposon RT without specific PE-like evidence in this seed table."

    # Group-II-intron RTs: functional RTs, but very different architecture from
    # MMLV PE scaffold.  A small subset gets moderate prior.
    if name == "Er-RT":
        return 0.52, "groupII_functional_prior", "Group-II intron RT; functional RT prior but not MMLV-like."
    if name == "Gs-RT":
        return 0.36, "groupII_low_moderate_prior", "Group-II intron RT; distant from PE scaffold."
    if family == "Group_II_Intron":
        return 0.18, "groupII_low_prior", "Group-II intron RT class is functional but not canonical PE scaffold."

    # Retron RTs: many functional, but not MMLV-like.  Vp96 receives a moderate
    # prior as a known named retron RT candidate; others are low/moderate.
    if name == "Vp96-RT":
        return 0.42, "retron_moderate_prior", "Retron RT candidate; distant from PE scaffold but allowed moderate activity prior."
    if family == "Retron":
        if name in {"Vc95-RT", "Rs-RT", "Ec48-RT", "Ne144-RT"}:
            return 0.30, "retron_low_moderate_prior", "Retron RT; weak-to-moderate functional prior, distant from PE scaffold."
        return 0.12, "retron_low_prior", "Retron RT without specific PE-like evidence in seed table."

    if family == "CRISPR-associated":
        return 0.12, "crispr_associated_low_prior", "CRISPR-associated RTs are distant from the canonical MMLV PE scaffold in this seed table."
    if family == "Other":
        return 0.10, "other_low_prior", "Other RT class without specific PE-like evidence in this seed table."
    if family == "Unclassified":
        return 0.08, "unclassified_low_prior", "Unclassified RT without specific PE-like evidence in this seed table."

    return 0.15, "default_low_prior", "No specific external prior rule assigned."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_prior_seed.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_dir / "rt_sequences.csv")
    rows = []
    for _, row in df.iterrows():
        prior, evidence_type, rationale = seed_prior(str(row["rt_name"]), str(row["rt_family"]))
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
    print(out.sort_values("external_prior_score", ascending=False).head(20).to_string(index=False))


if __name__ == "__main__":
    main()
