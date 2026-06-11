# External Prior Candidate — Model Card

## Purpose

This candidate explores whether a curated biological external prior can improve the Retroviral Wall Challenge score beyond purely algorithmic LOFO models.

## Inputs

- Base algorithmic model: `outputs/submission_candidate_v3/oof_predictions.csv`
- Curated prior table: `data/curated/external_prior_seed.csv`
- Claim-level PubMed audit: `data/curated/external_prior_claim_evidence.csv` and `outputs/external_prior_blend/evidence_report.md`

## Score variants

| variant | formula | PR-AUC | WSpearman | CLS | note |
|---|---|---:|---:|---:|---|
| best | `0.17*rank(v3) + 0.83*norm(prior)` | 0.9088 | 0.7427 | 0.8174 | highest local CLS |
| conservative | `0.35*rank(v3) + 0.65*norm(prior)` | 0.8716 | 0.7531 | 0.8080 | more weight on algorithmic v3; slightly lower CLS, higher WSpearman |
| balanced | `0.50*rank(v3) + 0.50*norm(prior)` | 0.8434 | 0.7303 | 0.7828 | half prior / half algorithmic |

The default `kaggle_submission.csv` in the external-prior package is the `best` variant.

## Caveat

This is a manually curated / literature-prior leaderboard experiment, not an unbiased fully automated model. It should not be presented as a clean generalization benchmark unless the prior construction is frozen before seeing the challenge labels and independently audited.

## Recommended reporting language

> We also tested a curated external-prior submission, where a transparent biological prior over RT classes/scaffolds was blended with the algorithmic v3 LOFO score. This substantially improved the local/public-style score, but we treat it separately from the purely algorithmic model because the prior is manually curated and should be interpreted as leaderboard exploration rather than an unbiased predictive model.
