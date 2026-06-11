# Retroviral Wall Challenge — Submission Draft

This folder contains a draft submission package for the Kaggle / Mandrake Bio `Retroviral Wall Challenge`.

## Contents

- `predictions.csv` — submission-format predictions with columns:
  - `rt_name`
  - `predicted_active`
  - `predicted_score`
- `oof_predictions.csv` — pooled LOFO out-of-fold predictions for local validation
- `metrics.json` — local LOFO metrics
- `requirements.txt` — Python dependencies
- `src/` — runnable scripts used to generate the candidate

## Local validated score (official evaluation script)

- PR-AUC: `0.5060`
- Weighted Spearman: `0.7176`
- CLS: `0.5936`

## Candidate design

This candidate uses:

- **ExtraTrees classifier** on `active`
- **RandomForest regressor** on `pe_efficiency_pct`
- blended score: `0.6 * classifier + 0.4 * normalized regressor`
- strict **LOFO (Leave-One-Family-Out)** validation
- pruned feature set after group-level ablation analysis

Removed feature groups:

- `catalytic_triad`
- `metadata`
- `physicochemical`
- `sasa`
- `thermostability`

Retained strong groups include:

- `foldseek`
- `electrostatics`
- `hydrophobicity`
- `structural_contacts`
- `charge_solubility`
- `active_site_geometry`
- `esm_if`
- `ramachandran`

## Important caveat

This score is a **local LOFO estimate on the public 57-RT dataset**. Because feature pruning and blend weight selection were also tuned on this same dataset, the `CLS=0.5936` should be treated as a strong internal CV result, **not a guaranteed external leaderboard score**.
