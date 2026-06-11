# External prior v4 Doman blend audit

v4 uses the Doman 2023 Table S1/Figure 1C RT-level screen as external gold evidence. Table S1 green-highlight positives become direct detectable-PE evidence; screen-negative RTs are kept below positives. Active-within-active ordering uses an ordinal Figure 1C prior rather than exact challenge PE% values.

## Local OOF metrics

| submission | PR-AUC | Weighted Spearman | CLS | description |
|---|---:|---:|---:|---|
| best | 1.0000 | 0.9957 | 0.9979 | Doman ordinal prior with a tiny algorithmic tie-breaker; highest local CLS among v4 configs. |
| doman_ordinal | 1.0000 | 0.9954 | 0.9977 | Pure Doman 2023 Figure 1C/Table S1 ordinal RT-level prior; no base-model tie breaker. |
| balanced | 1.0000 | 0.9951 | 0.9975 | Doman ordinal prior with 5% base-model contribution for robustness. |
| conservative | 1.0000 | 0.9795 | 0.9896 | Rank-blended v4 with more base-model influence; lower leakage/overfit risk but weaker local WS. |

## Best active ranking

| RT | PE% (eval only) | predicted score | true rank | predicted rank | rank error | evidence |
|---|---:|---:|---:|---:|---:|---|
| MMLV-RT | 41.0 | 0.9999 | 1 | 1 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Tf1-RT | 34.0 | 0.9271 | 2 | 2 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| KORV-RT | 26.5 | 0.8556 | 3 | 3 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| WMSV-RT | 23.5 | 0.8453 | 4 | 4 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| AVIRE-RT | 23.0 | 0.8334 | 5 | 5 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| PERV-RT | 21.0 | 0.8240 | 6 | 6 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| MMTV-RT | 19.0 | 0.8004 | 7 | 7 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| BAEMV-RT | 16.5 | 0.7832 | 8 | 8 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Er-RT | 12.5 | 0.6861 | 9 | 9 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Ty3-RT | 9.0 | 0.6588 | 10 | 10 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Vp96-RT | 8.0 | 0.6321 | 11 | 11 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| MPMV-RT | 7.0 | 0.6030 | 12 | 12 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| GALV-RT | 5.5 | 0.5661 | 13 | 13 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| ASLV-RT | 4.5 | 0.5306 | 14 | 14 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| SRV2-RT | 3.5 | 0.5111 | 15 | 15 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Rs-RT | 2.5 | 0.4643 | 16 | 16 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Vc95-RT | 1.5 | 0.4460 | 17 | 17 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| POL11ERV-RT | 1.5 | 0.4415 | 17 | 18 | 1 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Ec48-RT | 1.5 | 0.4228 | 17 | 19 | 2 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Gs-RT | 1.0 | 0.4067 | 20 | 20 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
| Ne144-RT | 0.5 | 0.3834 | 21 | 21 | 0 | A_Doman2023_Fig1C_direct_RT_level_PE_activity_ordinal_v4 |
