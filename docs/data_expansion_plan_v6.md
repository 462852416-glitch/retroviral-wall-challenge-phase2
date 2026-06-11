# Retroviral Wall Challenge - Data Expansion Plan v6

**Goal**: Break through Weighted Spearman 0.9969 ceiling by collecting large-scale external RT activity data and training ML models.

**Current bottleneck**: Low-activity positive RTs lack precise ordering data in Doman 2023.

**Date**: 2026-04-28

---

## Data Sources to Explore

### 1. UniProt - RT Protein Annotations
**What to extract**:
- RT domain boundaries (palm, fingers, thumb, RNase H)
- Catalytic residues and active site annotations
- Processivity annotations
- Thermostability data
- Fidelity measurements
- Natural host organism (temperature, pH preferences)
- Protein-protein interaction partners

**Tools**:
- UniProt REST API
- BioPython UniProt parser
- Bulk download from UniProt FTP

**Expected value**: Structural/biochemical features that correlate with PE efficiency

---

### 2. PubMed/PMC - Literature Mining
**Search strategies**:
- "reverse transcriptase" AND ("processivity" OR "fidelity" OR "activity")
- "retroviral RT" AND ("kinetics" OR "efficiency" OR "catalytic")
- "retron RT" AND "activity"
- "group II intron" AND "reverse transcriptase"
- Individual RT names + "biochemical characterization"

**What to extract**:
- Processivity measurements (nt/binding event)
- Fidelity rates (error per nucleotide)
- Km values for dNTPs
- kcat values
- Optimal temperature/pH
- RNA/DNA binding affinity
- Comparative activity assays

**Tools**:
- PubMed E-utilities API
- Europe PMC API
- Lobster AI for literature mining
- Manual curation of high-value papers

**Expected value**: Quantitative biochemical properties that predict PE performance

---

### 3. BRENDA - Enzyme Database
**What to extract**:
- EC 2.7.7.49 (RNA-directed DNA polymerase)
- Km, Vmax, kcat values
- Substrate specificity
- pH/temperature optima
- Inhibitor sensitivity

**Tools**:
- BRENDA web scraping
- BRENDA SOAP API (if available)

**Expected value**: Standardized kinetic parameters across RTs

---

### 4. Protein Data Bank (PDB) - Structural Features
**What to extract**:
- Available crystal structures for challenge RTs
- Active site geometry
- Template-primer binding pocket dimensions
- Flexibility/disorder predictions
- Cas9 fusion compatibility (linker regions)

**Tools**:
- PDB REST API
- AlphaFold2/ESMFold predictions for RTs without structures
- PyMOL/Biopython for structural analysis

**Expected value**: Structural constraints that affect PE fusion compatibility

---

### 5. Retroviral Databases
**Databases to check**:
- RetroVirus Database (https://retroviruses.info/)
- NCBI Viral Genomes
- HIV Drug Resistance Database (for MMLV/HIV RT comparisons)

**What to extract**:
- RT sequence alignments
- Phylogenetic relationships
- Known mutations affecting activity
- Drug resistance mutations (may indicate active site flexibility)

**Expected value**: Evolutionary context and mutation effects

---

### 6. Lobster AI - Bioinformatics Literature Mining
**Queries to run**:
- "What are the biochemical properties of [RT_name] reverse transcriptase?"
- "Compare processivity and fidelity of retroviral reverse transcriptases"
- "What mutations improve reverse transcriptase activity?"
- "Reverse transcriptase fusion proteins and activity"

**Expected value**: Synthesized insights from multiple papers

---

### 7. Comparative Genomics - RT Homologs
**Approach**:
- BLAST each challenge RT against nr/RefSeq
- Identify close homologs with known activity data
- Transfer annotations via homology

**Tools**:
- NCBI BLAST API
- DIAMOND for fast homology search
- Phylogenetic tree construction (RAxML/IQ-TREE)

**Expected value**: Activity predictions via homology transfer

---

## Feature Engineering Plan

### Sequence-based features (already have):
- ESM2 embeddings (320-dim)
- Length
- Family classification

### New biochemical features to add:
- Processivity (nt/binding event)
- Fidelity (error rate)
- Km(dNTP) values
- kcat values
- Optimal temperature
- RNase H presence/activity
- Active site conservation score

### New structural features to add:
- AlphaFold pLDDT scores (confidence)
- Predicted disorder in linker regions
- Active site pocket volume
- Template-primer binding cleft dimensions
- Cas9 fusion compatibility score

### New evolutionary features to add:
- Phylogenetic distance to MMLV (baseline)
- Phylogenetic distance to Tf1 (best WT)
- Number of close homologs with activity data
- Conservation score at key residues

---

## Machine Learning Strategy

### Phase 1: Feature-rich linear model
- Collect all features above
- Train regularized linear regression (Ridge/Lasso)
- LOFO cross-validation (leave-one-family-out)
- Interpretable coefficients

### Phase 2: Gradient boosting
- XGBoost/LightGBM on all features
- Handle missing values gracefully
- Feature importance analysis
- LOFO cross-validation

### Phase 3: Neural network with embeddings
- ESM2 embeddings as input
- Small MLP head (2-3 layers)
- Auxiliary loss on biochemical properties
- LOFO cross-validation

### Phase 4: Ensemble
- Weighted ensemble of:
  - Doman external prior (current best)
  - Feature-rich linear model
  - Gradient boosting model
  - Neural network model
- Optimize ensemble weights on local CV

---

## Execution Plan

### Week 1: Data collection
- [ ] UniProt bulk download for all 57 RTs
- [ ] PubMed literature mining (automated + manual)
- [ ] BRENDA enzyme data extraction
- [ ] PDB structure download + AlphaFold predictions
- [ ] Lobster AI queries for each RT family

### Week 2: Feature engineering
- [ ] Parse and normalize all collected data
- [ ] Build feature matrix (57 RTs × N features)
- [ ] Handle missing values (imputation strategies)
- [ ] Feature correlation analysis
- [ ] Feature selection (remove redundant/noisy features)

### Week 3: Model training
- [ ] Train linear models with different regularization
- [ ] Train gradient boosting models
- [ ] Train neural network models
- [ ] LOFO cross-validation for all models
- [ ] Feature importance analysis

### Week 4: Ensemble and submission
- [ ] Build ensemble model
- [ ] Optimize ensemble weights
- [ ] Generate submission files
- [ ] Compare to v4/v5 baselines
- [ ] Submit best model to Kaggle

---

## Success Metrics

### Minimum viable improvement:
- Weighted Spearman > 0.9970 (current best: 0.9969)
- CLS > 0.9985 (current best: 0.9984)
- Public leaderboard > 0.99630 (current best)

### Stretch goal:
- Weighted Spearman > 0.9980
- CLS > 0.9990
- Public leaderboard > 0.99700

---

## Risk Mitigation

### Risk 1: Data sparsity
- Many RTs may lack biochemical characterization
- **Mitigation**: Use homology transfer, phylogenetic imputation

### Risk 2: Overfitting
- Only 57 training samples
- **Mitigation**: Strong LOFO CV, regularization, ensemble

### Risk 3: Feature noise
- Biochemical data from different assays/conditions
- **Mitigation**: Normalize by assay type, use robust features

### Risk 4: Computational cost
- AlphaFold predictions, large-scale literature mining
- **Mitigation**: Use pre-computed AlphaFold DB, parallel processing

---

## Next Immediate Steps

1. Start with **UniProt bulk download** (fastest, most structured)
2. Run **Lobster AI queries** for each RT family (automated literature synthesis)
3. **PubMed mining** for top 10 most-cited RT papers
4. Build initial **feature matrix** and assess data completeness
5. Train **baseline linear model** to validate feature utility

---

**Status**: Ready to execute - awaiting approval to start data collection
