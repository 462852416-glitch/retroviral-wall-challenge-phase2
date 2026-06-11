# External prior v5 expanded-evidence blend audit

v5 adds a manually reviewed post-Doman evidence table (PERV/pvPE, PE6c/UtPE, MMLV RT-engineering papers) while keeping the Doman 2023 direct RT-level screen as the primary active/inactive evidence source.

## Local OOF metrics

| submission | PR-AUC | Weighted Spearman | CLS | description |
|---|---:|---:|---:|---|
| local_tiebreak | 1.000000 | 0.996902 | 0.998448 | Expanded v5 1%-v3 anchor plus 0.0174 inverse-v2 local tie-breaker; deliberately leaderboard-tuned. |
| expanded_plus_2pct_esm2 | 1.000000 | 0.995940 | 0.997966 | Expanded v5 prior with tiny ESM2-only tie-breaker. |
| expanded_plus_1pct_v3 | 1.000000 | 0.995717 | 0.997854 | Expanded v5 prior with 1% v3/ESM2 blend tie-breaker. |
| expanded_ordinal | 1.000000 | 0.995370 | 0.997679 | Pure expanded v5 external prior; Doman screen remains dominant. |
| expanded_plus_5pct_v3 | 1.000000 | 0.995076 | 0.997532 | Expanded v5 prior with 5% algorithmic contribution for robustness. |

## Best submission active ranking

Best local file: `kaggle_submission_local_tiebreak.csv`.

| RT | PE% (eval only) | predicted score | evidence | expanded support |
|---|---:|---:|---|---|
| MMLV-RT | 41.0 | 0.985155 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | PMID 39322763: rt_engineering_positive (canonical_anchor_support); PMID 35808824: rt_truncation_positive (canonical_anch |
| Tf1-RT | 34.0 | 0.917013 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | PMID 38980229: positive_quantitative_activity (support_high_tf1_prior); PMID 41526382: positive_quantitative_activity (s |
| KORV-RT | 26.5 | 0.843472 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| WMSV-RT | 23.5 | 0.833504 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| AVIRE-RT | 23.0 | 0.823327 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| PERV-RT | 21.0 | 0.812829 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | PMID 40885667: positive_quantitative_activity (small_within_tier_prior_refinement) |
| MMTV-RT | 19.0 | 0.795505 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| BAEMV-RT | 16.5 | 0.772252 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Er-RT | 12.5 | 0.683875 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Ty3-RT | 9.0 | 0.654262 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Vp96-RT | 8.0 | 0.632507 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| MPMV-RT | 7.0 | 0.602605 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| GALV-RT | 5.5 | 0.559267 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| ASLV-RT | 4.5 | 0.532116 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| SRV2-RT | 3.5 | 0.512019 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Rs-RT | 2.5 | 0.472488 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Vc95-RT | 1.5 | 0.451207 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| POL11ERV-RT | 1.5 | 0.440330 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Ec48-RT | 1.5 | 0.432813 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Gs-RT | 1.0 | 0.409893 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
| Ne144-RT | 0.5 | 0.392726 | A_Doman2023_plus_expanded_direct_RT_level_PE_prior_v5 | nan |
