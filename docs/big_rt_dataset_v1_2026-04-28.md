# Big RT Dataset v1 — UniProt universe + Doman-seeded propagation

Date: 2026-04-28

## Goal

Test the idea: do not limit the model to the 57 Kaggle RTs; collect a much larger RT universe, then combine that sequence-space structure with Doman prime-editing evidence.

This is deliberately not a small-sample neural network. With only 57 PE-labeled challenge RTs, direct NN training is likely to overfit. Instead, v1 uses a semi-supervised graph/ranking approach:

1. collect a broad unlabeled RT database from UniProt;
2. build sequence-space features using amino-acid k-mer TF-IDF;
3. use Doman/Kaggle challenge RTs as PE-specific seed labels;
4. propagate those seed scores through the large RT graph;
5. use the propagated score only as a tiny perturbation of the current best Doman prior.

## New scripts

- `src/collect_uniprot_rt_bigset.py`
  - broad UniProt RT collection.
  - fixed a pagination parser bug: UniProt `Link` headers contain comma-separated `fields=...`, so splitting the header on comma breaks the next-page URL.

- `src/collect_uniprot_rt_bigset_balanced.py`
  - family-balanced UniProt RT collection using targeted queries:
    - general PF00078 / RT search
    - retron
    - group II intron
    - LTR retrotransposon
    - CRISPR/Cas RT
    - retroviral
    - LINE / non-LTR

- `src/build_bigset_similarity_prior.py`
  - simple bigset-neighbor features and Doman-positive/Doman-negative sequence-neighbor tiebreaks.

- `src/build_bigset_label_propagation.py`
  - semi-supervised graph label propagation over challenge RTs + large UniProt RT set.

## Data collected

### Broad default bigset

Location: `data/external/rt_bigset/` *(ignored by git)*

- Raw UniProt rows fetched: 5000
- Clean exact-sequence-deduplicated rows: 4980
- Family distribution:
  - Unclassified_RT: 3542
  - Telomerase: 1202
  - Retroviral: 165
  - LTR_Retrotransposon: 56
  - Retron: 11
  - LINE_or_nonLTR: 3
  - Group_II_Intron: 1

This was too biased toward telomerase/unclassified hits.

### Family-balanced bigset

Location: `data/external/rt_bigset_balanced/` *(ignored by git)*

- Raw UniProt rows fetched: 6327
- Clean exact-sequence-deduplicated rows: 5894
- Family distribution:
  - LTR_Retrotransposon: 978
  - Retroviral: 974
  - Group_II_Intron: 967
  - Retron: 958
  - LINE_or_nonLTR: 927
  - Telomerase: 663
  - CRISPR-associated: 244
  - Unclassified_RT: 183

This is the better v1 bigset.

## Local results

Current public-best local baseline:

| submission | PR-AUC | weighted Spearman | CLS |
|---|---:|---:|---:|
| current_best | 1.000000 | 0.995659 | 0.997825 |

### Simple sequence/bigset-neighbor tiebreak

Neither the default nor balanced bigset simple-neighbor versions beat current best locally.

Best tied/safe version:

| submission | PR-AUC | weighted Spearman | CLS |
|---|---:|---:|---:|
| current_best | 1.000000 | 0.995659 | 0.997825 |
| lowpos_seqbig_eps0p001 | 1.000000 | 0.995659 | 0.997825 |

Larger perturbations mostly reduced CLS.

### Semi-supervised label propagation over balanced bigset

Output: `outputs/bigset_label_propagation_balanced/` *(ignored by git)*

Best local candidate:

| submission | PR-AUC | weighted Spearman | CLS |
|---|---:|---:|---:|
| labelprop_all_eps0p0001 | 1.000000 | 0.995803 | 0.997897 |
| current_best | 1.000000 | 0.995659 | 0.997825 |

So the first genuine "large RT dataset + Doman seed" method gives a small local improvement:

- Δ weighted Spearman: +0.000144
- Δ CLS: +0.000072

The effect is tiny, because eps is only `0.0001`. That is intentional: the bigset signal is only allowed to break local ties / near-ties, not overturn Doman's PE-specific ordering.

## Candidate to test on Kaggle after submit quota resets

Packaged folder:

`submission_draft_bigset_label_propagation_balanced/`

Primary candidate:

`submission_draft_bigset_label_propagation_balanced/kaggle_submission_labelprop_all_eps0p0001.csv`

Reason to test:

- It is the first v1 candidate that locally exceeds the current best CLS.
- It mostly preserves current Doman ordering.
- The changes are tiny, so public risk is lower than strong 3D/sequence perturbations.

Caveat:

- The local improvement comes mostly from ordering within very low/zero-efficiency groups and tiny perturbations, so public may or may not improve.
- This is still not a full PE-labeled external dataset; it is a semi-supervised unlabeled-RT-universe method.

## Interpretation

The user's idea is valid, but v1 confirms the key constraint:

- A large unlabeled RT dataset helps define sequence-space neighborhoods.
- Doman/PE data must remain the PE-specific supervision source.
- Directly pushing sequence-space signal too hard hurts local CLS.
- A very small label-propagation perturbation can improve local CLS and is worth public probing.

Next steps:

1. Submit `labelprop_all_eps0p0001` when Kaggle daily quota resets.
2. If public improves, grid-search smaller/larger eps around `0.00005–0.0005`.
3. Add BLAST/MMseqs nearest-neighbor features; k-mer TF-IDF is only a fast v1 approximation.
4. Add external PE literature labels beyond Doman; this is more likely to produce real breakthroughs than unlabeled sequence volume alone.
