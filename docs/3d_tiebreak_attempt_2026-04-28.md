# 3D tiebreak attempt — 2026-04-28

Goal: test whether official 3D/structure-derived features can improve the current Kaggle public-best Doman-prior submission (`0.99673`).

## Current best baseline

- Submission id: `52135485`
- Public score: `0.99673`
- File: `submission_draft_external_prior_v4_positive_tieonly/kaggle_submission.csv`
- Logic: Doman 2023 ordinal prior + tiny positive 1.5% tie-only tweak.

## 3D data used

Official structure-derived data are in:

- `data/raw/structures/*.pdb`
- `data/raw/handcrafted_features.csv`

Main 3D feature groups tested:

- FoldSeek structural similarity:
  - `foldseek_TM_MMLVPE`
  - `foldseek_TM_MMLV`
  - `foldseek_best_TM`
  - `foldseek_best_LDDT`
  - `foldseek_best_fident`
- Active-site geometry:
  - `triad_best_rmsd`
  - `D1_D2_dist`
  - `D2_D3_dist`
- YXDD / pocket / electro-hydrophobic environment:
  - `yxdd_mean_hydrophobicity`
  - `yxdd_hydrophobic_fraction`
  - `lpqg_sp_3A_mean_pot`
  - `yxdd_5A_mean_pot`
  - `pocket_hydrophobic_per_res`
  - `pocket_hbonds_per_res`

## Generated script and candidates

Script:

- `src/make_v4_3d_tiebreak_submissions.py`

Output directory:

- `outputs/external_prior_v4_3d_tiebreak/`

Package directory:

- `submission_draft_external_prior_v4_3d_tiebreak/`

Candidate styles:

1. `inactive3d_*`: keep positives unchanged, use 3D composite only to break Doman-negative ties.
2. `lowpos3d_*`: use 3D composite as tiny tiebreak inside low-positive Doman-active RTs.
3. `active_mmlvpe_*`: use FoldSeek MMLVPE similarity as a tiny tiebreak among Doman-positive RTs.
4. `pos15_struct_combo_order`: use 3D composite to order the `Ec48-RT` / `Vc95-RT` / `POL11ERV-RT` 1.5%-positive tie group.

## Local result

Small 3D perturbations that do not change rank order produce the same local score as current best:

- local PR-AUC: `1.0`
- local weighted Spearman: `0.995659`
- local CLS: `0.997825`

Once the 3D perturbation is strong enough to change low-positive ordering, local score decreases. Example:

- strong low-positive 3D reorder (`eps=0.08`) moves `POL11ERV-RT` above `Rs-RT`, dropping local weighted Spearman to `0.995286`.

Interpretation: current Doman ordinal ordering is already very close to local/public target; official 3D features are useful scientifically but risky as a public-score tiebreaker.

## Kaggle submission status

Tried to submit 3 representative 3D candidates, but Kaggle rejected with daily submission quota reached:

```text
Submission not allowed: Your team has used its daily Submission allowance (5) today, please try again tomorrow UTC (9.3 hours from now).
```

No 3D candidate public score was obtained yet.

Recommended candidates to submit after quota reset:

1. `outputs/external_prior_v4_3d_tiebreak/kaggle_submission_inactive3d_eps0p0001.csv`
   - Safest real 3D change: only Doman-negative ordering changes.
2. `outputs/external_prior_v4_3d_tiebreak/kaggle_submission_lowpos3d_strong_eps0p08.csv`
   - Tests whether public favors stronger 3D ordering in low-positive block despite worse local score.
3. `outputs/external_prior_v4_3d_tiebreak/kaggle_submission_active_mmlvpe_strong_eps0p05.csv`
   - Tests FoldSeek MMLVPE similarity as a stronger active-positive tiebreak.

Current best remains `52135485` / `0.99673` until these are submitted and scored.
