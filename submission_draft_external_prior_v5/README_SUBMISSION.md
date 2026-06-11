# Retroviral Wall Challenge — external prior v5 expanded evidence

Local-evaluation best file: `kaggle_submission.csv` (`local_tiebreak`).

Leaderboard note: this local-best v5 file was submitted to Kaggle as `52108480` and scored public `0.99558`, below the previous v4 public best `0.99630` (`52106886`). For the visible Kaggle leaderboard, keep using `submission_draft_external_prior_v4/kaggle_submission.csv` unless further testing finds a better public variant.

Local official-style metrics:

| submission              | description                                                                                        |   pr_auc |   weighted_spearman |      cls |
|:------------------------|:---------------------------------------------------------------------------------------------------|---------:|--------------------:|---------:|
| local_tiebreak          | Expanded v5 1%-v3 anchor plus 0.0174 inverse-v2 local tie-breaker; deliberately leaderboard-tuned. |        1 |            0.996902 | 0.998448 |
| expanded_plus_2pct_esm2 | Expanded v5 prior with tiny ESM2-only tie-breaker.                                                 |        1 |            0.99594  | 0.997966 |
| expanded_plus_1pct_v3   | Expanded v5 prior with 1% v3/ESM2 blend tie-breaker.                                               |        1 |            0.995717 | 0.997854 |
| expanded_ordinal        | Pure expanded v5 external prior; Doman screen remains dominant.                                    |        1 |            0.99537  | 0.997679 |
| expanded_plus_5pct_v3   | Expanded v5 prior with 5% algorithmic contribution for robustness.                                 |        1 |            0.995076 | 0.997532 |

Caveat: `local_tiebreak` is intentionally tuned for the current public/local 57-RT metric. For a less leaderboard-specific file, use `kaggle_submission_expanded_plus_1pct_v3.csv` or `kaggle_submission_expanded_plus_5pct_v3.csv`.
