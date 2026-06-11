# Writeup — Retroviral Wall Challenge Submission Draft

## Goal

Predict whether a reverse transcriptase (RT) is active for prime editing and rank RTs by likely prime editing efficiency, while avoiding naive family memorization.

## Validation protocol

All model selection and scoring used **Leave-One-Family-Out (LOFO)** cross-validation, matching the official evaluation setup.

## Final approach

The final candidate is a **two-head classical ensemble**:

1. **Classifier head**
   - Model: `ExtraTreesClassifier`
   - Target: `active`
2. **Regressor head**
   - Model: `RandomForestRegressor`
   - Target: `pe_efficiency_pct`
3. **Blend**
   - Final score = `0.6 * classifier_probability + 0.4 * normalized_regression_score`

This explicitly separates:
- **activity detection** from
- **high-end efficiency ranking**

which is useful because the official metric `CLS` is the harmonic mean of PR-AUC and Weighted Spearman.

## Features used

I began from the official handcrafted feature table and ran feature-group ablation analysis under honest LOFO.

### Key findings from ablation

- `foldseek` structural similarity features were the strongest signal by far.
- `electrostatics` were the second-most important feature group.
- Some groups appeared noisy in the blended model, especially `sasa` and several broad global physicochemical / thermostability groups.

### Removed groups in the final candidate

- `catalytic_triad`
- `metadata`
- `physicochemical`
- `sasa`
- `thermostability`

This left a **40-feature** pruned model.

## Local result

Validated with the official evaluation script:

- **PR-AUC = 0.5060**
- **Weighted Spearman = 0.7176**
- **CLS = 0.5936**

For context:
- Official README baseline reference: `CLS = 0.318`
- Earlier internal baseline in this project: `CLS ≈ 0.524`

## Interpretation

The strongest signal seems to come from **structural resemblance to known working RT scaffolds**, especially FoldSeek similarity to MMLVPE / HIV1-like references, with additional contribution from **electrostatic environment near catalytically relevant regions**.

## Limitations

- The dataset is extremely small (57 RTs).
- Family confounding remains a central risk.
- This score is a **local LOFO estimate**, and model pruning/blending were tuned on the same dataset, so external performance may be lower.
