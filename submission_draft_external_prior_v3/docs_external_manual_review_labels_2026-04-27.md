# Priority manual-review labels — 2026-04-27

Reviewed the 12 `priority_manual_review` papers from `data/curated/external_gold_literature_candidates.csv` and extracted evidence that can be used as gold / weak / prior labels for the Retroviral Wall Challenge external-data layer.

Main output: `data/curated/external_manual_review_labels.csv` (22 evidence rows).

## Label policy used

- **A_gold_variant / A_gold_contextual**: direct quantitative prime-editing activity for a named RT or RT variant. These can influence model calibration, but context must be preserved.
- **B_weak_***: clear prime-editing performance evidence, but confounded by guide RNA, delivery, Cas9, repair, or host-cell changes rather than RT identity. Use only as weak prior / annotation.
- **C_family_prior / C_background_method**: supports family-level biology or background; not enough for RT-level activity training.
- **D_context_specific_negative**: negative result in a narrow expression/system context; do not use as global negative.

## Highest-value extracted labels

1. **Doman 2023 / Cell / PMID 37657419**
   - 59 RT screen: 20/59 RTs show detectable PE activity; wild-type non-MMLV RTs remain below PE2.
   - **Tf1 wild type**: active but edit-type dependent; 15-fold worse than PE2 on challenging long/twinPE edits.
   - **rdTf1**: 1.8-fold over wild-type Tf1.
   - **rdEc48**: 8.6-fold over wild-type Ec48 but still ~8-fold lower than PE2.
   - **PE6a / evoEc48**: strong engineered retron-derived positive; 47% average editing at DNMT1 in primary T cells, 211-fold over WT Ec48.
   - **PE6b / evoTf1**: average PE levels equal to PEmax over eight tested edits.
   - **PE6c/PE6d**: best evidence for long/complex edit specialization; match or exceed PEmax for four longer/twinPE edits.

2. **Grünewald 2022 / Nat Biotechnol / PMID 36163548**
   - **Split MMLV-RT** works as efficiently as intact PE2.
   - **MMLV-RTΔRH** retains full-length-like activity; efficient or better in 10/11 HEK293T pegRNA/ngRNA pairs.
   - **engineered Marathon-RT** gives 5.2–7.9-fold improvement over WT Marathon, absolute PE 9.9–15%.

3. **Ma et al. 2026 / rice Tf1 / PMID 41938355**
   - **rPE20aV3 / codon-optimized evoTf1M4** achieved up to 18.75% precise 66-bp 3×FLAG insertion in rice, ~3-fold over original NM-PE.
   - Non-optimized rPE20a/evoTf1M4 failed in this rice context; marked as context-specific negative only.

4. **Eco1/retron papers / PMIDs 40744490 and 39658047**
   - Useful as retron-family functional priors, not direct prime-editor RT labels.

## Papers with no direct RT-level gold label

- PMID 40524061: pooled prime-editing methods/review; PEmax usage only.
- PMID 40963020: vPE/xPE error reduction; Cas9/architecture not RT identity.
- PMID 41728946: Bac-PE5Max delivery; delivery label only.
- PMID 40365017: systematic delivery/promoter/epegRNA optimization; PEmax/MMLV scaffold support only.
- PMID 40869263: FEN1 modifier improves PEmax; not RT identity.
- PMID 41341749: loop/guide engineering; not RT identity.
- PMID 40028019: iPSC protocol; background only.

## Next modeling recommendation

Do **not** simply append every B/C row as training positives. The safest next step is an evidence-weighted prior table:

- raise **Tf1-RT** prior specifically when variant/evolution/codon-optimized context is known; keep wild-type Tf1 below MMLV for complex edits;
- raise **Ec48-RT** only for engineered/evolved variants (rdEc48/PE6a), not generic retron RTs;
- keep **MMLV-RT and MMLV-RTΔRH** high-confidence positives;
- add **Marathon-RT engineered pentamutant** as positive group-II variant, but avoid boosting all group-II RTs;
- exclude FEN1/loop/Bac delivery/vPE rows from RT-activity training unless architecture features are modeled separately.
