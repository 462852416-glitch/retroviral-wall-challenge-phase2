# External prior v3 audit report
## What changed from v2
- Added `src/build_external_prior_v3.py`, which uses the manually curated labels in `data/curated/external_manual_review_labels.csv` as evidence annotations.
- Raised **Tf1-RT** from a generic functional LTR prior to direct PE-evidence tier because manual review found WT Tf1 PE activity plus rdTf1/evoTf1/PE6b/rice-codon-optimized evoTf1M4 evidence.
- Kept **MMLV-RT** as canonical PE scaffold, supported by split MMLV and MMLV-RTΔRH evidence.
- Kept **Ec48 wild type** low-moderate: PE6a/evoEc48 is strong, but this should not be transferred blindly to WT Ec48.
- Kept Eco1/retron, FEN1, loop, Bac-delivery, and vPE/xPE papers out of RT-activity gold labels unless they directly affect RT identity.

## Selected local scores

| submission | base transform | external transform | base weight | PR-AUC | Weighted Spearman | CLS | interpretation |
|---|---|---|---:|---:|---:|---:|---|
| best | base_raw | external_raw | 0.01 | 1.0000 | 0.8692 | 0.9300 | Highest local CLS; almost pure evidence-weighted prior with tiny algorithmic tie-breaker. |
| balanced | base_raw | external_rank | 0.25 | 0.9766 | 0.8758 | 0.9234 | Keeps strong external-prior ordering but gives 25% weight to algorithmic v3 scores. |
| conservative | base_rank | external_rank | 0.35 | 0.9441 | 0.8545 | 0.8971 | More algorithmic/base-model influence to reduce dependence on exact curated-prior magnitudes. |

Previous v2 best was PR-AUC 1.0000 / Weighted Spearman 0.7301 / CLS 0.8440. v3 improves the local score mainly by putting Tf1-RT just below MMLV-RT instead of below the generic retroviral block.

## Best submission top 30 ranking

| rank | rt_name | family | active | PE% | score | prior | prior type |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | MMLV-RT | Retroviral | 1 | 41.0 | 0.9999 | 1.00 | A_manual_mmlv_canonical_PE_scaffold |
| 2 | Tf1-RT | LTR_Retrotransposon | 1 | 34.0 | 0.8519 | 0.86 | A_manual_Tf1_direct_PE_evidence |
| 3 | WMSV-RT | Retroviral | 1 | 23.5 | 0.7472 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 4 | KORV-RT | Retroviral | 1 | 26.5 | 0.7472 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 5 | BAEMV-RT | Retroviral | 1 | 16.5 | 0.7470 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 6 | PERV-RT | Retroviral | 1 | 21.0 | 0.7465 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 7 | GALV-RT | Retroviral | 1 | 5.5 | 0.7465 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 8 | AVIRE-RT | Retroviral | 1 | 23.0 | 0.7457 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 9 | POL11ERV-RT | Retroviral | 1 | 1.5 | 0.7456 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 10 | MMTV-RT | Retroviral | 1 | 19.0 | 0.7436 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 11 | SRV2-RT | Retroviral | 1 | 3.5 | 0.7430 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 12 | MPMV-RT | Retroviral | 1 | 7.0 | 0.7421 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 13 | ASLV-RT | Retroviral | 1 | 4.5 | 0.7419 | 0.76 | retroviral_mmlv_like_prior_v3 |
| 14 | Ty3-RT | LTR_Retrotransposon | 1 | 9.0 | 0.5779 | 0.60 | ltr_functional_prior_v3 |
| 15 | Er-RT | Group_II_Intron | 1 | 12.5 | 0.5110 | 0.54 | groupII_functional_seed_v3 |
| 16 | Vp96-RT | Retron | 1 | 8.0 | 0.4875 | 0.52 | retron_moderate_seed_v3 |
| 17 | Gs-RT | Group_II_Intron | 1 | 1.0 | 0.2994 | 0.34 | groupII_low_moderate_seed_v3 |
| 18 | Vc95-RT | Retron | 1 | 1.5 | 0.2343 | 0.28 | retron_low_moderate_prior_v3 |
| 19 | Ne144-RT | Retron | 1 | 0.5 | 0.2335 | 0.28 | retron_low_moderate_prior_v3 |
| 20 | Rs-RT | Retron | 1 | 2.5 | 0.2319 | 0.28 | retron_low_moderate_prior_v3 |
| 21 | Ec48-RT | Retron | 1 | 1.5 | 0.2317 | 0.28 | retron_Ec48_WT_low_moderate_v3 |
| 22 | Ty1B-RT | LTR_Retrotransposon | 0 | 0.0 | 0.1125 | 0.16 | ltr_low_prior_v3 |
| 23 | Gypsy-RT | LTR_Retrotransposon | 0 | 0.0 | 0.1121 | 0.16 | ltr_low_prior_v3 |
| 24 | Line1-RT | LTR_Retrotransposon | 0 | 0.0 | 0.1105 | 0.16 | ltr_low_prior_v3 |
| 25 | Tel4c-RT | Group_II_Intron | 0 | 0.0 | 0.1084 | 0.16 | groupII_low_prior_v3 |
| 26 | GroupII_CLA-RT | Group_II_Intron | 0 | 0.0 | 0.1083 | 0.16 | groupII_low_prior_v3 |
| 27 | CHLRE | LTR_Retrotransposon | 0 | 0.0 | 0.1080 | 0.16 | ltr_low_prior_v3 |
| 28 | LtrA-RT | Group_II_Intron | 0 | 0.0 | 0.1071 | 0.16 | groupII_low_prior_v3 |
| 29 | FoxC-RT | LTR_Retrotransposon | 0 | 0.0 | 0.1057 | 0.16 | ltr_low_prior_v3 |
| 30 | Bel-RT | LTR_Retrotransposon | 0 | 0.0 | 0.0519 | 0.10 | ltr_distant_or_uncertain_low_prior_v3 |

## Caveats
- `best` is still an external-prior-heavy candidate and should be presented as a curated biological-prior submission, not as a purely learned model.
- `PR-AUC=1.0000` remains a public-style overfit risk. Keep the balanced/conservative files as alternatives if avoiding an over-aggressive prior is more important than maximizing local CLS.
- The v3 score is more biologically defensible than v2 because the major score change is directly tied to manual-review evidence for Tf1-derived PE systems.
