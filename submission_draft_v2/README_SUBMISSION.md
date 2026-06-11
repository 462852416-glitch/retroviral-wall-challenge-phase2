# Retroviral Wall Challenge — Submission Draft v2

This is the current best local LOFO candidate for the Kaggle / Mandrake Bio `Retroviral Wall Challenge`.

## Files

- `predictions.csv` — submission-format predictions with columns:
  - `rt_name`
  - `predicted_active`
  - `predicted_score`
- `oof_predictions.csv` — pooled LOFO out-of-fold predictions for local validation
- `metrics.json` — local LOFO metrics
- `kept_features.txt` — exact handcrafted feature columns retained after pruning
- `requirements.txt` — Python dependencies
- `src/` — scripts used to reproduce the candidate

## Local validated score using official evaluation script

- PR-AUC: `0.5426`
- Weighted Spearman: `0.7210`
- CLS: `0.6192`

Command used for validation:

```bash
python /tmp/retroviral_repo/evaluation/evaluate.py --predictions outputs/submission_candidate_v2/predictions.csv
```

## Candidate design

This candidate uses the strongest search-time model rather than the larger forest refit:

- ExtraTreesClassifier on `active`
  - `n_estimators=160`
  - `min_samples_leaf=2`
  - `class_weight="balanced"`
  - `random_state=42`
- RandomForestRegressor on `pe_efficiency_pct`
  - `n_estimators=140`
  - `min_samples_leaf=2`
  - `random_state=42`
- blended score: `0.6 * classifier + 0.4 * normalized regressor`
- strict LOFO validation by `rt_family`
- pruned handcrafted feature set

Removed feature groups:

- `catalytic_triad`
- `metadata`
- `physicochemical`
- `sasa`
- `thermostability`

Retained strong signals include:

- `foldseek`
- `electrostatics`
- `hydrophobicity`
- `structural_contacts`
- `charge_solubility`
- `active_site_geometry`
- `esm_if`
- `ramachandran`

## Reproduce

From project root:

```bash
python src/train_submission_candidate_v2.py
```

If using the project venv:

```bash
./.venv/bin/python src/train_submission_candidate_v2.py
```

## Caveat

This is still a local LOFO estimate on the 57-RT public dataset. Feature pruning, blend weight, and model choice were selected on this same small dataset, so `CLS=0.6192` is a strong internal candidate, not a guaranteed external leaderboard score.
