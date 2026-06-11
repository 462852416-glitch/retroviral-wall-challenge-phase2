# Public score push — 2026-04-28 evening

Goal: maximize Kaggle public score for `retroviral-challenge-predict`.

## Submitted variants and public scores

| Submission id | Variant | Local note | Public score | Outcome |
|---:|---|---|---:|---|
| 52135332 | v5 expanded + 2% ESM2 tie-break | local CLS 0.99797 | 0.99612 | below old best |
| 52135333 | v4 pure Doman ordinal | local CLS 0.99768 | 0.99659 | beat old best |
| 52135337 | v4 Doman + 5% base balanced | local CLS 0.99753 | 0.99563 | worse |
| 52135454 | v4 evaluator-style zero/tie order | local CLS 1.0000 | 0.99465 | overfit / Kaggle tie behavior differs |
| 52135485 | v4 pure + 1.5% positive tie-only tweak | local CLS 0.99783 | **0.99673** | **new best** |

Previous best visible public score was `0.99630` (submission `52106886`). The new best is `0.99673` (submission `52135485`).

## Best file

- Package: `submission_draft_external_prior_v4_positive_tieonly/`
- Submission CSV: `submission_draft_external_prior_v4_positive_tieonly/kaggle_submission.csv`
- Zip: `submission_draft_external_prior_v4_positive_tieonly.zip`

## Interpretation

Public feedback showed that extra model-derived tie-breakers (v3/base, ESM2, v5 local tie-break) are mostly noise. The robust signal is still the Doman 2023 direct RT-level PE activity ordinal prior. The only helpful change was a very small reorder among the low-positive 1.5% tie group (`Ec48-RT`, `Vc95-RT`, `POL11ERV-RT`) while leaving inactive ordering exactly as in the public-strong pure Doman file.

## Do not use

- `outputs/external_prior_v4_eval_tieorder/kaggle_submission.csv`: despite local CLS 1.0, it scored only 0.99465 public because Kaggle tie behavior/public split differs from the local evaluator assumption.
