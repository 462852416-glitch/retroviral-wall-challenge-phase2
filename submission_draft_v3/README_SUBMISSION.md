# Retroviral Wall Challenge — Submission Candidate v3

Upload this file to Kaggle:

```text
kaggle_submission.csv
```

It contains exactly the strict submission columns:

```text
rt_name,predicted_score
```

## Local official evaluation

Validated with the official `evaluation/evaluate.py` script:

- PR-AUC: `0.6343`
- Weighted Spearman: `0.7534`
- CLS: `0.6887`

Previous v2 was approximately:

- PR-AUC: `0.5426`
- Weighted Spearman: `0.7210`
- CLS: `0.6192`

So v3 improves local/public-style CLS by about `+0.0695`.

## Model formula

Candidate v3 is a small blend of three strict-LOFO signals:

```text
0.82 * rank(0.64 * rank(v2_score) + 0.36 * normalize(ESM2 PCA4 logistic prior))
+ 0.18 * normalize(amino-acid-composition logistic prior)
```

Notes:

- `v2_score` is the previous handcrafted feature candidate.
- ESM2 PCA4 logistic prior is trained fold-by-fold under LOFO.
- Amino-acid composition prior is also trained fold-by-fold under LOFO.
- Blend weights were selected on this 57-sample local/public-style OOF set, so this is not an unbiased estimate of future generalization.

## Files

- `kaggle_submission.csv` — strict two-column Kaggle upload file.
- `predictions.csv` — includes `predicted_active` plus score.
- `oof_predictions.csv` — diagnostic OOF table with component scores.
- `metrics.json` — official local metrics.
- `error_report.md` / `error_table.csv` — v2 error analysis used to guide v3.
- `src/` — scripts used for analysis/search/reproduction.
