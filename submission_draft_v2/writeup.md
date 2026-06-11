# Method Summary

The final candidate is intentionally conservative because the dataset has only 57 RTs and strong evolutionary-family structure. The model uses official handcrafted features, removes feature groups that looked noisy under group ablation, and evaluates using strict Leave-One-Family-Out cross-validation.

## Model

For each held-out family, two models are trained on the remaining families:

1. ExtraTrees classifier to predict binary activity.
2. RandomForest regressor to predict PE efficiency percentage.

The final continuous score is:

```text
0.6 * classifier_probability + 0.4 * minmax_scaled_regressor_prediction
```

## Feature pruning

Removed groups:

- catalytic_triad
- metadata
- physicochemical
- sasa
- thermostability

This keeps the strongest structural and neighborhood-derived signals, especially FoldSeek, electrostatics, hydrophobicity, structural contacts, charge/solubility, active-site geometry, ESM-IF, and Ramachandran features.

## Local validation

Official evaluation script on pooled LOFO predictions:

```text
PR-AUC            0.5426
Weighted Spearman 0.7210
CLS               0.6192
```

## Interpretation

The classifier improves active/inactive separation while the regressor helps rank high-efficiency active RTs, which matters strongly for the weighted Spearman component.

## Risk

All feature/model choices were tuned on the same 57 public RTs, so the candidate may overfit local LOFO. It should be submitted, but leaderboard behavior may be lower than the internal estimate.
