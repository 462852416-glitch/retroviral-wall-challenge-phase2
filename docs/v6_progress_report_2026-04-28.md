# Retroviral Wall Challenge - v6 Progress Report

**Date**: 2026-04-28  
**Goal**: Break through Weighted Spearman 0.9969 ceiling via large-scale external data + ML

---

## What Was Accomplished Today

### 1. Data Collection (3 parallel tasks completed)

#### ✅ Lobster AI Literature Mining
- **Output**: `lobster_rt_biochemistry.csv` (38 RTs)
- **Coverage**: 32/57 RTs matched to base data
- **Quality**: 5 high-quality, 12 medium, 22 low
- **Key data**: Processivity, fidelity, Km, optimal temp/pH
- **Best RTs**: HIV-1, MMLV, R2, MarathonRT, Tf1

#### ✅ PubMed High-Value Papers
- **Output**: `pubmed_rt_papers.csv` (13 papers)
- **Coverage**: 7 papers with quantitative comparison tables
- **Key finding**: Group II intron RTs are 10-100x more processive than retroviral RTs
- **Performance ranking**: MarathonRT (32kb) > R2 (2kb) > Engineered MMLV (1.5kb) > WT MMLV (24nt)

#### ✅ UniProt Annotations
- **Output**: `uniprot_rt_annotations.csv` (57 RTs)
- **Coverage**: 43/57 RTs found in UniProt (75.4%)
- **Data quality**: Good structural annotations (domains, active sites), but no kinetic parameters
- **Best coverage**: Retroviral (83.3%), LTR Retrotransposons (81.8%)

### 2. Feature Engineering

**Built comprehensive feature matrix v6**:
- **Shape**: 57 samples × 21 features
- **Features**:
  - Sequence: protein length
  - Biochemistry: processivity (log), fidelity (log), Km (log), optimal temp, temp deviation
  - Structure: RT domain, RNase H, active sites
  - Data quality: quality score
  - Evidence: Doman screen index
  - Family: 7 one-hot encoded families
  - Missingness indicators: has_processivity_data, has_fidelity_data, has_km_data

**Key challenge**: Many features are qualitative ("High", "Moderate", "Low") and had to be mapped to numeric estimates.

### 3. Baseline Model Training

**LOFO Cross-Validation Results**:

| Model | RMSE | R² | Weighted Spearman |
|-------|------|-----|-------------------|
| Ridge | 7.88 | 0.28 | 0.4927 |
| RandomForest | 7.26 | 0.39 | 0.6549 |
| **GradientBoosting** | 9.71 | -0.09 | **0.6917** |

**Best**: GradientBoosting with Weighted Spearman = **0.6917**

---

## Current Status vs. Goals

### Target Metrics:
- ✅ Minimum: Weighted Spearman > 0.9970 (current best: 0.9969)
- ❌ **Current v6**: Weighted Spearman = 0.6917

### Gap Analysis:
- **v4 (Doman external prior)**: 0.9957 Weighted Spearman
- **v6 (ML with biochemistry)**: 0.6917 Weighted Spearman
- **Gap**: -0.3040 (v6 is significantly worse)

---

## Why v6 Underperformed

### 1. **Data Sparsity**
- Only 32/57 RTs have processivity data
- Most data is qualitative ("High", "Moderate") not quantitative
- Mapping qualitative → numeric introduces noise

### 2. **Feature Quality**
- Biochemical features are estimates, not measurements
- UniProt lacks kinetic parameters
- Literature data is heterogeneous (different assays, conditions)

### 3. **Small Sample Size**
- Only 57 training samples
- LOFO CV is very harsh (leaves out entire families)
- ML models struggle with high-dimensional, low-sample regimes

### 4. **Doman Evidence is Dominant**
- v4 uses direct RT-level PE screening data from Doman 2023
- Biochemical features (processivity, fidelity) don't directly predict PE efficiency
- PE efficiency depends on many factors beyond RT biochemistry (pegRNA design, Cas9 fusion, cellular context)

---

## Next Steps (Recommendations)

### Option A: Hybrid Approach (Recommended)
**Combine v4 Doman prior + v6 biochemical features as tie-breakers**

1. Use Doman evidence as primary signal (like v4)
2. Add biochemical features as secondary signals for:
   - Low-activity positives (where Doman has no quantitative data)
   - Family-level priors
   - Uncertainty estimation
3. Ensemble: `0.95 * Doman_prior + 0.05 * ML_biochem`

**Expected improvement**: Small but stable (+0.0005 to +0.0020 Weighted Spearman)

### Option B: Better Feature Engineering
**Focus on features that directly correlate with PE**

1. **Structural compatibility**:
   - Linker flexibility (disorder prediction)
   - Cas9 fusion compatibility
   - RNase H domain presence/activity

2. **Phylogenetic features**:
   - Distance to MMLV (baseline)
   - Distance to Tf1 (best WT)
   - Homology-based transfer

3. **ESM2 embeddings**:
   - Already have ESM2 data
   - Train on ESM2 + biochemical features
   - Use as fallback for RTs without Doman evidence

### Option C: More Data Collection
**Target high-value missing data**

1. **Quantitative processivity measurements**:
   - Search for papers with direct RT processivity assays
   - Focus on challenge RTs (especially low-positives)

2. **PE-specific features**:
   - pegRNA binding affinity
   - Template-primer stability
   - Cellular localization

3. **Experimental validation**:
   - If this is a real competition, consider wet-lab validation of top uncertain RTs

---

## Files Created Today

### Data:
- `data/external/lobster_rt_biochemistry.csv`
- `data/external/pubmed_rt_papers.csv`
- `data/external/uniprot_rt_annotations.csv`
- `data/processed/feature_matrix_v6.csv`
- `data/processed/X_features_v6.csv`
- `data/processed/y_labels_v6.csv`
- `data/processed/feature_metadata_v6.csv`

### Reports:
- `outputs/lobster_literature_mining_report.md`
- `outputs/pubmed_mining_report.md`
- `outputs/uniprot_data_collection_report.md`
- `outputs/v6_baseline_results.json`

### Code:
- `src/build_feature_matrix_v6.py`
- `src/train_v6_baseline.py`
- `docs/data_expansion_plan_v6.md`

---

## Conclusion

**Today's work successfully collected large-scale external RT biochemistry data**, but the pure ML approach (v6) **underperforms the Doman external prior (v4)** by a large margin.

**Key insight**: For this specific challenge, **direct PE screening evidence (Doman 2023) is far more valuable than general RT biochemistry**. Processivity and fidelity don't directly predict PE efficiency.

**Recommended path forward**: **Hybrid approach** - use Doman as primary signal, add biochemical features as tie-breakers for low-activity positives.

**Realistic expectation**: Breaking through 0.9970 Weighted Spearman will be very difficult without:
1. More direct PE efficiency measurements for low-activity RTs
2. Figure 1C digitization (attempted but failed)
3. Or accepting that v4 (0.9963 public) is near the ceiling for this dataset

---

**Status**: v6 data collection complete, baseline trained, ready for hybrid modeling or alternative approaches.
