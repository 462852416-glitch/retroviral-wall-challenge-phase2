# External Prior — Claim-Level PubMed Evidence

This is a compact audit table for the broad assumptions used by the curated prior. It is not a complete systematic review.

## canonical_mmlv_prime_editor

- Claim: Prime editors use an engineered M-MLV reverse transcriptase scaffold.
- Query: `prime editing "M-MLV" reverse transcriptase`
- PubMed count: `6`
- Top hits:
  - PMID:41938355 — Enhancing the efficiency of nuclease-based prime editing in rice with the Tf1 reverse transcriptase. (aBIOTECH, 2026 Jun)
  - PMID:38811740 — Structural basis for pegRNA-guided reverse transcription by a prime editor. (Nature, 2024 Jul)
  - PMID:37505431 — An optimized prime editing system for efficient modification of the pig genome. (Science China. Life sciences, 2023 Dec)

## prime_editor_rt_structure

- Claim: Prime editing activity depends on Cas9-nickase/RT/pegRNA structural context, not generic RT activity alone.
- Query: `structural basis prime editor reverse transcriptase pegRNA`
- PubMed count: `1`
- Top hits:
  - PMID:38811740 — Structural basis for pegRNA-guided reverse transcription by a prime editor. (Nature, 2024 Jul)

## truncated_rt_pe

- Claim: RT truncation/engineering can change prime editor performance.
- Query: `truncated reverse transcriptase enhances prime editing`
- PubMed count: `1`
- Top hits:
  - PMID:35808824 — A truncated reverse transcriptase enhances prime editing by split AAV vectors. (Molecular therapy : the journal of the American Society of Gene Therapy, 2022 Sep 7)

## ltr_retrotransposon_rt

- Claim: LTR retrotransposons such as Tf1/Ty3 encode functional reverse transcriptases, but are distant from M-MLV-like PE scaffolds.
- Query: `Tf1 Ty3 LTR retrotransposon reverse transcriptase`
- PubMed count: `2`
- Top hits:
  - PMID:29232693 — Host factors that promote retrotransposon integration are similar in distantly related eukaryotes. (PLoS genetics, 2017 Dec)
  - PMID:17286166 — Characterization of AFLAV, a Tf1/Sushi retrotransposon from Aspergillus flavus. (Mycopathologia, 2007 Feb)

## groupII_intron_rt

- Claim: Group II introns encode reverse transcriptase/maturase proteins, a functional but distinct RT class.
- Query: `"group II intron" "reverse transcriptase"`
- PubMed count: `184`
- Top hits:
  - PMID:41890004 — Real-Time Visualization of G2L4 Reverse Transcriptase in DNA Repair via Microhomology-Mediated End Joining. (bioRxiv : the preprint server for biology, 2026 Mar 17)
  - PMID:41876443 — Genomic landscape reveals the dominance of self-catalytic, high-copy group II introns in PMU-deficient complete genomes of PWB phytoplasmas. (Journal of microbiology (Seoul, Korea), 2026 Mar 19)
  - PMID:41648247 — An Alternative DNA Endonuclease Activity is Associated with the LINE-1 ORF2-encoded Protein. (bioRxiv : the preprint server for biology, 2026 Jan 20)

## retron_rt

- Claim: Retrons encode reverse transcriptases, but are a distinct bacterial RT class from canonical PE scaffolds.
- Query: `retron reverse transcriptase bacterial`
- PubMed count: `84`
- Top hits:
  - PMID:41992038 — Diversity-generating retroelements for programmable targeted hypermutagenesis. (Nature biotechnology, 2026 Apr 16)
  - PMID:41665008 — Structural basis of Retron-Eco8-mediated antiphage defense. (Nucleic acids research, 2026 Feb 5)
  - PMID:41459745 — Structurally related phage helicases trigger type III-A3 retron-mediated anti-phage defense across diverse tailed phage families. (Nucleic acids research, 2025 Nov 26)

## retroviral_rt_diversity

- Claim: Retroviral reverse transcriptases are diverse; M-MLV-like scaffold similarity is only a prior, not a guarantee of PE activity.
- Query: `retroviral reverse transcriptase diversity MMLV`
- PubMed count: `2`
- Top hits:
  - PMID:10585503 — Metal binding and activation of the ribonuclease H domain from moloney murine leukemia virus. (Protein engineering, 1999 Nov)
  - PMID:8588921 — Secondary structure in the 3' UTR of EGF and the choice of reverse transcriptases affect the detection of message diversity by RT-PCR. (BioTechniques, 1995 Nov)
