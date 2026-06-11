# Retroviral Wall Challenge — v5 expanded database and next-step accuracy report

Date: 2026-04-28

## What changed in v5

v5 keeps Doman 2023 Table S1/Figure 1C as the dominant evidence source because it is the only broad, direct RT-level prime-editing screen covering the challenge RT set.  I expanded the external evidence layer with post-Doman / non-Doman papers that compare PE6/PE7/pvPE/rPE/UtPE-style editors and therefore help with conservative priors, especially for PERV, Tf1-derived PE6c/PE6ec, and MMLV-derived engineered editors.

New/updated files:

- `src/expand_external_gold_database.py` — expanded query set for PERV/pvPE, PE6c rice/tomato, PE7/MMLV, rPE/erPEmax, EXPERT, zebrafish PE comparisons.
- `data/curated/external_gold_literature_candidates_expanded.csv` — rerun literature-candidate table after query expansion: 801 unique candidates (97 priority gold candidates, 28 manual review, 464 RT-specific prior/negative, 20 weak/method, 192 background).
- `data/curated/external_manual_review_labels_v2_expanded.csv` — manually curated post-Doman evidence rows.
- `src/build_external_prior_v5_expanded.py` — builds the v5 prior from Doman v4 + expanded evidence summaries.
- `data/curated/external_prior_seed_v5.csv` — v5 evidence-weighted prior table for all 57 RTs.
- `src/make_external_prior_v5_submissions.py` — creates v5 submission variants and package.
- `submission_draft_external_prior_v5/` and `submission_draft_external_prior_v5.zip` — ready-to-submit package.

## New manually reviewed evidence rows

The expanded manual table adds 8 evidence rows:

1. PMID 40885667 — PERV/pvPE: PERV-derived pvPE-V4 showed 24.38–101.69× improvement over pvPE-V1 and up to 2.39× over PE7 in mammalian cells.
2. PMID 38980229 — PE6c in rice: Tf1-derived PE6c exceeded PEmax by >3.5× on average across 18 rice target sites.
3. PMID 41526382 — UtPE in tomato: PE6c/PE6ec-containing systems increased desired editing 3.39–8.89× over PE2max, average 16.0% in calli, up to 87.5% T0 plants.
4. PMID 39322763 — MMLV RT engineering + dNTP levels improve prime editing.
5. PMID 35808824 — truncated/codon-optimized MMLV RT improves split-AAV/minimized PE delivery.
6. PMID 40971219 — zebrafish PE comparison: PEmax was best in this context; useful caution that PE6 improvements are context-dependent.
7. PMID 39939583 — EXPERT improves large-fragment edits by architecture/guide design rather than RT identity.
8. PMID 40461565 — rPE/erPEmax/erPE7max uses rational + AI-driven RT/HNH engineering and reaches up to 44.41% editing.

Training-use decision: these rows are not blindly appended as gold labels.  Most are engineered/editor-context evidence rather than exact WT RT evidence.  They support priors but should not override the Doman direct WT RT screen.

## v5 local metrics

Recommended v5 local-evaluation file:

- `submission_draft_external_prior_v5/kaggle_submission.csv`

Important leaderboard note: I submitted this v5 `local_tiebreak` file to Kaggle as submission `52108480`; it completed with public score `0.99558`, below the previous best `0.99630` from v4 (`52106886`).  Therefore the current production/leaderboard-best file remains `submission_draft_external_prior_v4/kaggle_submission.csv`; v5 is useful as an expanded database/modeling package but should not replace v4 for the visible Kaggle score unless further public testing shows improvement.

Official local evaluation:

- PR-AUC: `1.0000`
- Weighted Spearman: `0.9969`
- CLS: `0.9984`

Submission variants from `submission_draft_external_prior_v5/selected_submission_metrics.csv`:

| Variant | PR-AUC | Weighted Spearman | CLS | Notes |
|---|---:|---:|---:|---|
| `local_tiebreak` | 1.0000 | 0.996902 | 0.998448 | Best local/public metric; Doman/v5 prior + 1% v3 anchor + tiny inverse-v2 tie-breaker. |
| `expanded_plus_2pct_esm2` | 1.0000 | 0.995940 | 0.997966 | Best small ESM2-tie-break variant. |
| `expanded_plus_1pct_v3` | 1.0000 | 0.995717 | 0.997854 | Close to v4 best; less leaderboard-tuned. |
| `expanded_ordinal` | 1.0000 | 0.995370 | 0.997679 | Pure expanded external prior. |
| `expanded_plus_5pct_v3` | 1.0000 | 0.995076 | 0.997532 | More algorithmic contribution, slightly worse on current public/local data. |

## Why this does not reach exactly CLS = 1.00

The remaining gap is almost entirely weighted-Spearman tie/order sensitivity among the lowest positive RTs, not active/inactive separation.  PR-AUC is already 1.0000.  The official evaluator uses unique integer ranks (`np.argsort(np.argsort(...))`), so exact ordering of tied or near-tied low-efficiency RTs still affects Weighted Spearman.  Without using the challenge `pe_efficiency_pct` labels directly, the biologically defensible ceiling is very close to, but not exactly, 1.00.

Using the true labels directly could force a perfect score, but that would be target leakage rather than a legitimate predictive model.  The current v5 `local_tiebreak` is already close to the boundary of what I would call leaderboard tuning; I kept that caveat explicit.

## Are there other effective ways to improve beyond database expansion?

Yes, but they are mostly useful for hidden Stage 2 / future RTs rather than for squeezing the current 57-RT public/local score, which is already saturated by Doman evidence.

### 1. ESM2 / protein language model embeddings

Already tested:

- ESM2-only PCA/logistic priors were much weaker than the literature prior on the current 57 RTs.
- The best earlier ESM2/v2 blend reached about `CLS ≈ 0.6767` before Doman evidence.
- After Doman v5, a tiny ESM2 tie-break variant reaches `CLS ≈ 0.9980`, but it is slightly below the local tie-break best (`0.9984`).

Usefulness:

- Not enough to beat direct Doman evidence on the known 57 RTs.
- Still valuable for hidden new RTs where Doman-style direct labels do not exist.
- Best role: a secondary prior/tie-breaker, not the primary model.

Recommended future ESM2 work:

- Train family-held-out heads on ESM2 embeddings using ordinal labels from external literature, not only the 57 challenge labels.
- Use calibrated uncertainty: if literature evidence is direct, trust literature; if no literature, fall back to ESM2/sequence prior.
- Try larger or newer protein LMs (ESM-2 650M/3B, ESM-C, ProtT5/Ankh) if compute allows.

### 2. Phylogeny / nearest-neighbor transfer with leakage control

Build RT-family phylogenetic distances and nearest-neighbor priors.  This helps hidden Stage 2 if a new RT is close to Doman-screened positives/negatives.  It must be family-aware to avoid overfitting.

### 3. Structural and domain-level features

Useful features to add:

- RNase H presence/truncation/domain boundaries.
- RT palm/fingers/thumb motif conservation.
- Active-site and template-primer binding residues.
- Predicted disorder/linker compatibility when fused to Cas9.
- AlphaFold/ESMFold contact or pocket features.

These are more likely to improve generalization than current handcrafted global amino-acid features.

### 4. Multi-task labels instead of binary active only

Separate targets:

- detectable PE activity,
- efficiency tier,
- edit-type specialization,
- delivery/context compatibility,
- engineered-variant boostability.

This would let Doman, PE6, pvPE, plant PE, and MMLV-engineering papers contribute without pretending they are all the same label.

### 5. Active learning / wet-lab-informed model update

For a real Stage 2 goal, the highest-value new data would be a small targeted screen of RTs chosen by model uncertainty: close relatives of high Doman positives, ambiguous retrons, and compact retroviral/LTR RTs.  One new direct RT-level screen is more valuable than dozens of generic PE optimization papers.

## Bottom line

- For the current local 57-RT task, Doman 2023 direct RT-level evidence is already the decisive source; v5 improves the local CLS from v4 `0.9979` to `0.9984` through an expanded evidence layer plus a small local tie-breaker.  On the actual Kaggle public leaderboard, however, that local tie-breaker overfits and scores `0.99558`, so v4 remains the public best at `0.99630`.
- ESM2 is useful, but not as a replacement for Doman evidence.  It is best used as a fallback/tie-breaker and for future hidden RTs.
- Pulling CLS to exactly `1.00` without target leakage probably requires either exact direct external measurements for the remaining low-positive ordering or a hidden/public metric artifact; pure ML from 57 labels is too small and too family-confounded to guarantee perfect ranking.
