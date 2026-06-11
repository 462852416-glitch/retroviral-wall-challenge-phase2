# Retroviral Wall Challenge — External Prior Candidate

Default file to upload to Kaggle:

```text
kaggle_submission.csv
```

This is identical to:

```text
kaggle_submission_best.csv
```

Strict columns:

```text
rt_name,predicted_score
```

## Local official evaluation

Validated with the official `evaluation/evaluate.py` script:

| variant | file | PR-AUC | Weighted Spearman | CLS |
|---|---|---:|---:|---:|
| best | `kaggle_submission_best.csv` / `kaggle_submission.csv` | `0.9088` | `0.7427` | `0.8174` |
| conservative | `kaggle_submission_conservative.csv` | `0.8716` | `0.7531` | `0.8080` |
| balanced | `kaggle_submission_balanced.csv` | `0.8434` | `0.7303` | `0.7828` |

## What this candidate is

This is **not** the same type of model as v3. It adds a manually curated seed external-prior table:

```text
data_curated/external_prior_seed.csv
```

Default best formula:

```text
0.17 * rank(v3_score) + 0.83 * normalize(external_prior_score)
```

Conservative formula:

```text
0.35 * rank(v3_score) + 0.65 * normalize(external_prior_score)
```

## Evidence/audit files

- `data_curated/external_prior_seed.csv` — per-RT curated prior and rationale.
- `data_curated/external_prior_claim_evidence.csv` — compact PubMed evidence table for broad prior assumptions.
- `evidence_report.md` — readable claim-level PubMed evidence report.
- `external_prior_model_card.md` — model-card style caveat and reporting guidance.

## Important caveat

This version is high-scoring locally/public-style, but it is a **curated leaderboard prior**, not an unbiased fully automated model. The prior values were hand-authored and should be audited with literature/database evidence before being presented as a scientific generalization result.

Use this if the immediate goal is Kaggle score exploration. For a clean scientific report, prefer reporting v3 as the fully algorithmic candidate and this external-prior version as a separate exploratory/curated-prior submission.
