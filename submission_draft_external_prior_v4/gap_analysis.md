# External prior v3 gap analysis

v3 already separates active vs inactive very strongly. Remaining CLS improvement should target active-within-active ordering, especially retroviral block ordering and low-positive retron/group-II ordering.

## Highest-priority curation targets

| RT | family | PE% | predicted rank | true rank | rank error | priority | search focus |
|---|---|---:|---:|---:|---:|---|---|
| Ec48-RT | Retron | 1.5 | 19 | 17 | 2 | high | WT Ec48 low positive; distinguish WT Ec48 from PE6a/evoEc48. |

## Full active ranking table

| RT | family | PE% | score | prior | true rank | predicted rank | rank error | priority | focus |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| MMLV-RT | Retroviral | 41.0 | 0.9999 | 1.00 | 1 | 1 | 0 | low | Find direct RT-level PE efficiency or variant evidence. |
| Tf1-RT | LTR_Retrotransposon | 34.0 | 0.9271 | 0.93 | 2 | 2 | 0 | low | Find direct RT-level PE efficiency or variant evidence. |
| KORV-RT | Retroviral | 26.5 | 0.8556 | 0.86 | 3 | 3 | 0 | low | High-efficiency retroviral RT; need RT-level PE efficiency evidence to rank vs WMSV/Tf1/MMLV. |
| WMSV-RT | Retroviral | 23.5 | 0.8453 | 0.85 | 4 | 4 | 0 | low | Predicted very high; need external evidence to justify ordering relative to KORV/AVIRE/PERV. |
| AVIRE-RT | Retroviral | 23.0 | 0.8334 | 0.84 | 5 | 5 | 0 | low | True PE% high but v3 ranks it mid retroviral block; search avian retrovirus RT PE evidence. |
| PERV-RT | Retroviral | 21.0 | 0.8240 | 0.83 | 6 | 6 | 0 | low | True PE% high; need evidence to rank above lower retroviral positives. |
| MMTV-RT | Retroviral | 19.0 | 0.8004 | 0.81 | 7 | 7 | 0 | low | True PE% moderate-high but v3 block ranking underplaces it; search MMTV RT PE/structure evidence. |
| BAEMV-RT | Retroviral | 16.5 | 0.7832 | 0.79 | 8 | 8 | 0 | low | True PE% moderate; v3 high block maybe okay but needs evidence. |
| Er-RT | Group_II_Intron | 12.5 | 0.6861 | 0.70 | 9 | 9 | 0 | low | Should rank above Ty3/Vp96 by local PE%; seek group-II PE efficiency evidence. |
| Ty3-RT | LTR_Retrotransposon | 9.0 | 0.6588 | 0.67 | 10 | 10 | 0 | low | Moderate positive; v3 slightly over Er. Need exact PE efficiency evidence. |
| Vp96-RT | Retron | 8.0 | 0.6321 | 0.65 | 11 | 11 | 0 | low | Moderate retron seed; need RT-level evidence vs retron low positives. |
| MPMV-RT | Retroviral | 7.0 | 0.6030 | 0.62 | 12 | 12 | 0 | low | Low/moderate positive; need evidence to rank below stronger retroviral RTs. |
| GALV-RT | Retroviral | 5.5 | 0.5661 | 0.58 | 13 | 13 | 0 | low | True PE% lower than many retrovirals; avoid overranking solely because it is MMLV-like. |
| ASLV-RT | Retroviral | 4.5 | 0.5306 | 0.55 | 14 | 14 | 0 | low | Low positive but v3 ranks high in retroviral block; need down-ranking evidence. |
| SRV2-RT | Retroviral | 3.5 | 0.5111 | 0.53 | 15 | 15 | 0 | low | Low positive but v3 ranks high in retroviral block; need down-ranking evidence. |
| Rs-RT | Retron | 2.5 | 0.4643 | 0.49 | 16 | 16 | 0 | low | Retron low positive; v3 under-ranks relative to Vc95/Ne144; search exact retron RT evidence. |
| POL11ERV-RT | Retroviral | 1.5 | 0.4415 | 0.46 | 17 | 18 | 1 | low | Low positive but v3 ranks high in retroviral block; major Weighted Spearman risk. |
| Vc95-RT | Retron | 1.5 | 0.4460 | 0.47 | 17 | 17 | 0 | low | Retron low positive; verify whether prior should exceed Rs/Ec48. |
| Ec48-RT | Retron | 1.5 | 0.4228 | 0.45 | 17 | 19 | 2 | high | WT Ec48 low positive; distinguish WT Ec48 from PE6a/evoEc48. |
| Gs-RT | Group_II_Intron | 1.0 | 0.4067 | 0.43 | 20 | 20 | 0 | low | Low group-II positive; should stay below Er/Ty3/Vp96 but above inactive group-II. |
| Ne144-RT | Retron | 0.5 | 0.3834 | 0.41 | 21 | 21 | 0 | low | Lowest active retron; avoid overranking over Rs/Ec48 without evidence. |

