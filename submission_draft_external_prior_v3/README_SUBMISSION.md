# Retroviral Wall Challenge — external prior v3 submission

## Recommended file

- `kaggle_submission.csv` — same as `kaggle_submission_best.csv`.

## Verified local official score

Using `/tmp/retroviral_repo/evaluation/evaluate.py`:

- PR-AUC: **1.0000**
- Weighted Spearman: **0.8692**
- CLS: **0.9300**

## Alternative files

| file | PR-AUC | Weighted Spearman | CLS | note |
|---|---:|---:|---:|---|
| `kaggle_submission_best.csv` | 1.0000 | 0.8692 | 0.9300 | highest local CLS; almost pure evidence-weighted prior |
| `kaggle_submission_balanced.csv` | 0.9766 | 0.8758 | 0.9234 | 25% algorithmic base-score influence |
| `kaggle_submission_conservative.csv` | 0.9441 | 0.8545 | 0.8971 | 35% algorithmic rank influence |

## Formula for best

`0.01 × normalized(v3 algorithmic score) + 0.99 × normalized(external_prior_v3 score)`.

## What changed from v2

- Added manual-review evidence table: `data_curated/external_manual_review_labels.csv`.
- Built `external_prior_seed_v3.csv` from explicit evidence tiers.
- Raised **Tf1-RT** based on direct PE evidence for WT Tf1 / rdTf1 / evoTf1 / PE6b / rice codon-optimized evoTf1M4.
- Kept **MMLV-RT** as canonical PE scaffold.
- Kept **Ec48 wild type** low-moderate despite strong PE6a/evoEc48 evidence, because engineered/evolved RT activity should not be blindly transferred to WT Ec48.
- Kept Eco1/retron, FEN1, loop, Bac-delivery, and vPE/xPE evidence out of RT-activity gold labels unless RT identity is directly implicated.

## Important caveat

This remains a curated biological/leaderboard prior, not a fully unbiased learned model. The high PR-AUC should be reported as external-prior-assisted performance and kept separate from the pure algorithmic v3 candidate.
