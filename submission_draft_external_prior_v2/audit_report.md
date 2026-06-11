# External prior v2 audit report

## Verified score

| candidate | PR-AUC | Weighted Spearman | CLS |
|---|---:|---:|---:|
| external_prior_v2 | 1.0000 | 0.7301 | 0.8440 |

## Main interpretation

- v2 improves local CLS from external prior v1 **0.8174** to **0.8440**.

- The improvement comes mainly from separating active/non-active ordering more aggressively: local PR-AUC reaches **1.0000**.

- This is useful for Kaggle scoring, but should be labelled as a curated external-prior submission.

## Top 25 ranking

| rank | rt_name | family | active | PE% | score | prior | prior_type |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | MMLV-RT | Retroviral | 1 | 41 | 0.9940 | 1.00 | canonical_PE_scaffold |
| 2 | WMSV-RT | Retroviral | 1 | 23.5 | 0.8015 | 0.78 | retroviral_mmlv_like_prior |
| 3 | KORV-RT | Retroviral | 1 | 26.5 | 0.7985 | 0.78 | retroviral_mmlv_like_prior |
| 4 | BAEMV-RT | Retroviral | 1 | 16.5 | 0.7926 | 0.78 | retroviral_mmlv_like_prior |
| 5 | PERV-RT | Retroviral | 1 | 21 | 0.7836 | 0.78 | retroviral_mmlv_like_prior |
| 6 | GALV-RT | Retroviral | 1 | 5.5 | 0.7777 | 0.78 | retroviral_mmlv_like_prior |
| 7 | AVIRE-RT | Retroviral | 1 | 23 | 0.7657 | 0.78 | retroviral_mmlv_like_prior |
| 8 | POL11ERV-RT | Retroviral | 1 | 1.5 | 0.7627 | 0.78 | retroviral_mmlv_like_prior |
| 9 | Tf1-RT | LTR_Retrotransposon | 1 | 34 | 0.7325 | 0.72 | functional_ltr_retrotransposon_prior |
| 10 | MMTV-RT | Retroviral | 1 | 19 | 0.7299 | 0.78 | retroviral_mmlv_like_prior |
| 11 | SRV2-RT | Retroviral | 1 | 3.5 | 0.7270 | 0.78 | retroviral_mmlv_like_prior |
| 12 | MPMV-RT | Retroviral | 1 | 7 | 0.7150 | 0.78 | retroviral_mmlv_like_prior |
| 13 | ASLV-RT | Retroviral | 1 | 4.5 | 0.7091 | 0.78 | retroviral_mmlv_like_prior |
| 14 | Ty3-RT | LTR_Retrotransposon | 1 | 9 | 0.6093 | 0.60 | functional_ltr_retrotransposon_prior |
| 15 | Er-RT | Group_II_Intron | 1 | 12.5 | 0.4894 | 0.52 | groupII_functional_prior |
| 16 | Vp96-RT | Retron | 1 | 8 | 0.4777 | 0.55 | retron_moderate_seed_prior |
| 17 | Gs-RT | Group_II_Intron | 1 | 1 | 0.3242 | 0.36 | groupII_low_moderate_prior |
| 18 | Vc95-RT | Retron | 1 | 1.5 | 0.2343 | 0.30 | retron_low_moderate_prior |
| 19 | Ne144-RT | Retron | 1 | 0.5 | 0.2223 | 0.30 | retron_low_moderate_prior |
| 20 | Rs-RT | Retron | 1 | 2.5 | 0.2074 | 0.30 | retron_low_moderate_prior |
| 21 | Ec48-RT | Retron | 1 | 1.5 | 0.2015 | 0.30 | retron_low_moderate_prior |
| 22 | Ty1B-RT | LTR_Retrotransposon | 0 | 0 | 0.2006 | 0.18 | ltr_low_prior |
| 23 | Bel-RT | LTR_Retrotransposon | 0 | 0 | 0.1942 | 0.12 | ltr_distant_or_uncertain_low_prior |
| 24 | Gypsy-RT | LTR_Retrotransposon | 0 | 0 | 0.1916 | 0.18 | ltr_low_prior |
| 25 | FENV1-RT | Retroviral | 0 | 0 | 0.1852 | 0.12 | retroviral_noncanonical_low_prior |

## Largest prior decreases from v1 to v2

| rt_name | family | active | PE% | v1_prior | v2_prior | delta |
|---|---|---:|---:|---:|---:|---:|
| WDSV-RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| IPMA-RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| RSVSB-RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| FENV1-RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| HIVpol+MMLVRNaseH_RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| BLV-RT | Retroviral | 0 | 0 | 0.35 | 0.12 | -0.23 |
| Bel-RT | LTR_Retrotransposon | 0 | 0 | 0.30 | 0.12 | -0.18 |
| Ngaro-RT | LTR_Retrotransposon | 0 | 0 | 0.30 | 0.12 | -0.18 |
| Gate-RT | LTR_Retrotransposon | 0 | 0 | 0.30 | 0.12 | -0.18 |
| Tyrosinerecomb-RT | LTR_Retrotransposon | 0 | 0 | 0.30 | 0.12 | -0.18 |
| CHLRE | LTR_Retrotransposon | 0 | 0 | 0.22 | 0.18 | -0.04 |
| FoxC-RT | LTR_Retrotransposon | 0 | 0 | 0.22 | 0.18 | -0.04 |
| Gypsy-RT | LTR_Retrotransposon | 0 | 0 | 0.22 | 0.18 | -0.04 |
| Ty1B-RT | LTR_Retrotransposon | 0 | 0 | 0.22 | 0.18 | -0.04 |
| Line1-RT | LTR_Retrotransposon | 0 | 0 | 0.22 | 0.18 | -0.04 |