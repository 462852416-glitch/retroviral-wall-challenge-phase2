# Retroviral Wall Challenge — external prior v4 submission

Recommended Kaggle upload file:

- `kaggle_submission.csv` — same as `kaggle_submission_best.csv`

This v4 package expands the external evidence database and adds a direct RT-level Doman 2023 evidence layer.

Key evidence additions:

- `external_gold_literature_candidates_expanded.csv`: 565 Europe PMC candidate records from RT/prime-editing searches.
- `doman_2023_table_s1_rt_screen_evidence.csv`: parsed Doman 2023 Table S1 / Figure 1C screen evidence for all 57 challenge RTs.
- `external_prior_seed_v4.csv`: evidence-weighted RT prior using Doman screen-positive vs screen-negative labels and conservative ordinal active ordering.

Local official evaluation for recommended file is saved in `official_eval.txt`.

Caveat: v4 is an evidence-weighted literature/leaderboard prior, not an unbiased learned model. It is biologically much more defensible than v3 because it uses direct RT-level Doman Table S1/Figure 1C evidence, but it may still be overfit to the public challenge structure.
