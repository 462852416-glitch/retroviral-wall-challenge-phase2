# Retroviral Wall Challenge — Error Analysis

## Global metrics

- PR-AUC: `0.5426`
- Weighted Spearman: `0.7210`
- CLS: `0.6192`

## Family breakdown

| family | n | active | mean active score | mean inactive score | within-family PR-AUC |
|---|---:|---:|---:|---:|---:|
| CRISPR-associated | 5 | 0 | nan | 0.365 | nan |
| Group_II_Intron | 5 | 2 | 0.304 | 0.129 | 1.0000 |
| LTR_Retrotransposon | 11 | 2 | 0.444 | 0.316 | 0.5833 |
| Other | 5 | 0 | nan | 0.243 | nan |
| Retron | 12 | 5 | 0.116 | 0.142 | 0.4465 |
| Retroviral | 18 | 12 | 0.476 | 0.434 | 0.7275 |
| Unclassified | 1 | 0 | nan | 0.107 | nan |

## Highest-scoring inactive RTs (false-positive pressure)

| rt_name | rt_family | active | pe_efficiency_pct | predicted_score | pred_rank | eff_rank | error_type |
|---|---|---|---|---|---|---|---|
| WDSV-RT | Retroviral | 0 | 0.0000 | 0.6986 | 1 | 56 | high_score_inactive; |
| Bel-RT | LTR_Retrotransposon | 0 | 0.0000 | 0.5823 | 6 | 30 | high_score_inactive; |
| FENV1-RT | Retroviral | 0 | 0.0000 | 0.5807 | 8 | 52 | high_score_inactive; |
| IPMA-RT | Retroviral | 0 | 0.0000 | 0.5647 | 10 | 54 | high_score_inactive; |
| CaMV-RT | Other | 0 | 0.0000 | 0.5070 | 12 | 40 | high_score_inactive; |
| FuRT-Cas1-RT | CRISPR-associated | 0 | 0.0000 | 0.4850 | 13 | 24 | high_score_inactive; |
| Ngaro-RT | LTR_Retrotransposon | 0 | 0.0000 | 0.3927 | 17 | 36 | high_score_inactive; |
| Gate-RT | LTR_Retrotransposon | 0 | 0.0000 | 0.3850 | 18 | 33 | high_score_inactive; |
| ROSE-CRISPR-RT | CRISPR-associated | 0 | 0.0000 | 0.3840 | 19 | 26 | high_score_inactive; |
| Tyrosinerecomb-RT | LTR_Retrotransposon | 0 | 0.0000 | 0.3728 | 20 | 38 | high_score_inactive; |
| A.platensis-Cas1-RT | CRISPR-associated | 0 | 0.0000 | 0.3706 | 21 | 22 |  |
| Retron86-RT | Retron | 0 | 0.0000 | 0.3350 | 23 | 46 |  |

## Lowest-scoring active RTs (false-negative pressure)

| rt_name | rt_family | active | pe_efficiency_pct | predicted_score | pred_rank | eff_rank | error_type |
|---|---|---|---|---|---|---|---|
| Ec48-RT | Retron | 1 | 1.5000 | 0.0150 | 56 | 17 | low_score_active; |
| Rs-RT | Retron | 1 | 2.5000 | 0.0572 | 54 | 16 | low_score_active; |
| Ne144-RT | Retron | 1 | 0.5000 | 0.0685 | 51 | 21 | low_score_active; |
| Vc95-RT | Retron | 1 | 1.5000 | 0.1875 | 41 | 18 | low_score_active; |
| Vp96-RT | Retron | 1 | 8.0000 | 0.2506 | 37 | 11 | low_score_active;high_efficiency_underranked; |
| ASLV-RT | Retroviral | 1 | 4.5000 | 0.2750 | 33 | 14 | low_score_active; |
| Gs-RT | Group_II_Intron | 1 | 1.0000 | 0.2924 | 32 | 20 | low_score_active; |
| MPMV-RT | Retroviral | 1 | 7.0000 | 0.3014 | 31 | 12 | low_score_active; |
| SRV2-RT | Retroviral | 1 | 3.5000 | 0.3127 | 27 | 15 |  |
| Er-RT | Group_II_Intron | 1 | 12.5000 | 0.3161 | 26 | 9 | high_efficiency_underranked; |
| MMTV-RT | Retroviral | 1 | 19.0000 | 0.3430 | 22 | 7 | high_efficiency_underranked; |
| Ty3-RT | LTR_Retrotransposon | 1 | 9.0000 | 0.4265 | 16 | 10 | high_efficiency_underranked; |

## High-efficiency active RTs ranked too low

| rt_name | rt_family | active | pe_efficiency_pct | predicted_score | pred_rank | eff_rank | error_type |
|---|---|---|---|---|---|---|---|
| Vp96-RT | Retron | 1 | 8.0000 | 0.2506 | 37 | 11 | low_score_active;high_efficiency_underranked; |
| Er-RT | Group_II_Intron | 1 | 12.5000 | 0.3161 | 26 | 9 | high_efficiency_underranked; |
| MMTV-RT | Retroviral | 1 | 19.0000 | 0.3430 | 22 | 7 | high_efficiency_underranked; |
| Tf1-RT | LTR_Retrotransposon | 1 | 34.0000 | 0.4615 | 14 | 2 | high_efficiency_underranked; |
| Ty3-RT | LTR_Retrotransposon | 1 | 9.0000 | 0.4265 | 16 | 10 | high_efficiency_underranked; |
| AVIRE-RT | Retroviral | 1 | 23.0000 | 0.5261 | 11 | 5 |  |
| PERV-RT | Retroviral | 1 | 21.0000 | 0.5735 | 9 | 6 |  |
| KORV-RT | Retroviral | 1 | 26.5000 | 0.5889 | 4 | 3 |  |
| MMLV-RT | Retroviral | 1 | 41.0000 | 0.5946 | 2 | 1 |  |
| WMSV-RT | Retroviral | 1 | 23.5000 | 0.5844 | 5 | 4 |  |
| BAEMV-RT | Retroviral | 1 | 16.5000 | 0.5940 | 3 | 8 |  |

## Diagnosis

- PR-AUC is the main bottleneck: several inactive RTs are ranked above many active RTs.
- Retron is the weakest family: active Retron RTs receive lower mean scores than inactive Retron RTs.
- The model has reasonable high-end ranking for several retroviral RTs, but misses key active/high-efficiency examples such as Tf1/MMTV/Vp96.
- Next step should add sequence-neighbor evidence under strict LOFO rather than only retuning tree hyperparameters.
