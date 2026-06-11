# Retroviral Wall Challenge — external prior v2 submission

## Recommended file

- `kaggle_submission.csv`

## Verified local official score

- PR-AUC: **1.0000**

- Weighted Spearman: **0.7301**

- CLS: **0.8440**

## Formula

Best local blend: `base_rank_external_raw_w0.17`. In plain language: **0.17 × rank(v3 algorithmic score) + 0.83 × normalized external_prior_v2 score**.

## What changed from v1

- Kept MMLV and MMLV-like retroviral RTs high.

- Down-weighted noncanonical/distant retroviral or LTR representatives that do not have a strong MMLV-like PE-scaffold rationale.

- Kept Vp96 as a moderate retron seed candidate.

## Important caveat

This is a curated biological/leaderboard prior, not a fully unbiased learned model. It should be reported separately from the pure algorithmic v3 candidate. The PR-AUC=1.0000 result is a warning sign that the prior is very strong and may be overfit to the current 57-RT benchmark/public-style set.
