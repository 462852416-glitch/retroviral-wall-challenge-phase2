#!/usr/bin/env python3
"""
Train Phase 2 model with expanded features:
- ESM2 embeddings
- Phylogenetic features (distance to MMLV/Tf1, conservation)
- UniProt bigset similarity (to 49 cluster centroids)
- Handcrafted features
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import json

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "phase2_expanded_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_all_features():
    """Load and merge all feature sources."""
    print("Loading features...")
    
    # Base data
    df = pd.read_csv(RAW_DIR / "rt_sequences.csv")
    
    # ESM2 embeddings
    esm2_data = np.load(RAW_DIR / "esm2_embeddings.npz", allow_pickle=True)
    esm2_df = pd.DataFrame(
        esm2_data['embeddings'],
        index=esm2_data['names']  # Changed from 'rt_names' to 'names'
    )
    esm2_df.columns = [f"esm2_{i}" for i in range(esm2_df.shape[1])]
    esm2_df['rt_name'] = esm2_df.index
    
    # Phylogenetic features
    phylo_df = pd.read_csv(DERIVED_DIR / "phylogenetic_features.csv")
    
    # Bigset similarity
    bigset_sim = pd.read_csv(DERIVED_DIR / "rt_to_centroid_similarity.csv", index_col=0)
    # Transpose if needed (rows should be RTs, columns should be centroids)
    if bigset_sim.shape[0] < 50:  # Likely transposed
        bigset_sim = bigset_sim.T
    bigset_sim.columns = [f"bigset_sim_{i}" for i in range(bigset_sim.shape[1])]
    bigset_sim['rt_name'] = bigset_sim.index
    bigset_sim = bigset_sim.reset_index(drop=True)
    
    # Handcrafted features (filter out string columns)
    handcrafted_df = pd.read_csv(RAW_DIR / "handcrafted_features.csv")
    # Drop string columns except rt_name (used for merge)
    string_cols = [col for col in handcrafted_df.columns 
                   if handcrafted_df[col].dtype == 'object' and col != 'rt_name']
    print(f"Dropping string columns from handcrafted: {string_cols}")
    handcrafted_df = handcrafted_df.drop(columns=string_cols)
    
    # Merge all
    merged = df[['rt_name', 'rt_family', 'active', 'pe_efficiency_pct']].copy()
    merged = merged.merge(esm2_df, on='rt_name', how='left')
    merged = merged.merge(phylo_df, on='rt_name', how='left')
    merged = merged.merge(bigset_sim, on='rt_name', how='left')
    merged = merged.merge(handcrafted_df, on='rt_name', how='left')
    
    print(f"Loaded {len(merged)} RTs with {merged.shape[1]} total features")
    
    return merged

def prepare_features(df, feature_groups=None):
    """
    Prepare feature matrix.
    
    Args:
        feature_groups: List of feature prefixes to include
                       (e.g., ['esm2_', 'phylo_', 'bigset_sim_'])
    """
    # Identify feature columns
    exclude_cols = ['rt_name', 'rt_family', 'active', 'pe_efficiency_pct', 'sequence']
    
    if feature_groups:
        feature_cols = []
        for col in df.columns:
            if col in exclude_cols:
                continue
            if any(col.startswith(prefix) for prefix in feature_groups):
                feature_cols.append(col)
    else:
        feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    X = df[feature_cols].fillna(0).values
    y_active = df['active'].values
    y_efficiency = df['pe_efficiency_pct'].fillna(0).values
    
    return X, y_active, y_efficiency, feature_cols

def lofo_cv(df, feature_groups=None, model_type='ridge'):
    """Leave-One-Family-Out cross-validation."""
    print(f"\nRunning LOFO CV with {model_type}...")
    
    families = df['rt_family'].unique()
    oof_preds = np.zeros(len(df))
    
    for family in families:
        print(f"  Fold: {family}")
        
        train_mask = df['rt_family'] != family
        test_mask = df['rt_family'] == family
        
        train_df = df[train_mask]
        test_df = df[test_mask]
        
        # Prepare features
        X_train, y_train_active, y_train_eff, feature_cols = prepare_features(
            train_df, feature_groups
        )
        X_test, _, _, _ = prepare_features(test_df, feature_groups)
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # PCA (optional)
        if X_train_scaled.shape[1] > 100:
            n_components = min(50, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])
            pca = PCA(n_components=n_components, random_state=42)
            X_train_scaled = pca.fit_transform(X_train_scaled)
            X_test_scaled = pca.transform(X_test_scaled)
        
        # Train model
        if model_type == 'ridge':
            model = Ridge(alpha=1.0, random_state=42)
            model.fit(X_train_scaled, y_train_eff)
            preds = model.predict(X_test_scaled)
            preds = np.clip(preds, 0, 100)
        
        elif model_type == 'rf_classifier':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=5,
                min_samples_leaf=2,
                class_weight='balanced',
                random_state=42
            )
            model.fit(X_train_scaled, y_train_active)
            preds = model.predict_proba(X_test_scaled)[:, 1]
        
        elif model_type == 'gbm':
            model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(X_train_scaled, y_train_eff)
            preds = model.predict(X_test_scaled)
            preds = np.clip(preds, 0, 100)
        
        oof_preds[test_mask] = preds
    
    # Compute metrics
    y_active = df['active'].values
    y_eff = df['pe_efficiency_pct'].fillna(0).values
    
    # PR-AUC
    pr_auc = auc(*precision_recall_curve(y_active, oof_preds)[:2][::-1])
    
    # Weighted Spearman (approximate with correlation)
    from scipy.stats import spearmanr
    active_mask = y_active == 1
    if active_mask.sum() > 1:
        spearman = spearmanr(y_eff[active_mask], oof_preds[active_mask])[0]
    else:
        spearman = 0.0
    
    # CLS
    cls = (pr_auc + spearman) / 2
    
    print(f"  PR-AUC: {pr_auc:.4f}")
    print(f"  Weighted Spearman: {spearman:.4f}")
    print(f"  CLS: {cls:.4f}")
    
    return {
        'pr_auc': pr_auc,
        'weighted_spearman': spearman,
        'cls': cls,
        'oof_preds': oof_preds
    }

def main():
    # Load data
    df = load_all_features()
    
    # Test different feature combinations
    experiments = [
        {
            'name': 'baseline_esm2_only',
            'feature_groups': ['esm2_'],
            'model': 'ridge'
        },
        {
            'name': 'esm2_phylo',
            'feature_groups': ['esm2_', 'dist_to_', 'branch_', 'depth_', 'avg_conservation'],
            'model': 'ridge'
        },
        {
            'name': 'esm2_bigset',
            'feature_groups': ['esm2_', 'bigset_sim_'],
            'model': 'ridge'
        },
        {
            'name': 'all_features',
            'feature_groups': None,  # Use all
            'model': 'ridge'
        },
        {
            'name': 'all_features_rf',
            'feature_groups': None,
            'model': 'rf_classifier'
        },
        {
            'name': 'all_features_gbm',
            'feature_groups': None,
            'model': 'gbm'
        }
    ]
    
    results = []
    
    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"Experiment: {exp['name']}")
        print(f"{'='*60}")
        
        result = lofo_cv(
            df,
            feature_groups=exp['feature_groups'],
            model_type=exp['model']
        )
        
        result['name'] = exp['name']
        result['feature_groups'] = exp['feature_groups']
        result['model'] = exp['model']
        results.append(result)
        
        # Save OOF predictions
        oof_df = df[['rt_name', 'rt_family', 'active', 'pe_efficiency_pct']].copy()
        oof_df['predicted_score'] = result['oof_preds']
        oof_df.to_csv(OUTPUT_DIR / f"{exp['name']}_oof.csv", index=False)
    
    # Summary
    summary_df = pd.DataFrame([
        {
            'name': r['name'],
            'model': r['model'],
            'pr_auc': r['pr_auc'],
            'weighted_spearman': r['weighted_spearman'],
            'cls': r['cls']
        }
        for r in results
    ])
    
    summary_df = summary_df.sort_values('cls', ascending=False)
    summary_df.to_csv(OUTPUT_DIR / "experiment_summary.csv", index=False)
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(summary_df.to_string(index=False))
    
    # Save best config
    best = summary_df.iloc[0]
    best_config = {
        'name': best['name'],
        'model': best['model'],
        'cls': float(best['cls']),
        'pr_auc': float(best['pr_auc']),
        'weighted_spearman': float(best['weighted_spearman'])
    }
    
    with open(OUTPUT_DIR / "best_config.json", 'w') as f:
        json.dump(best_config, f, indent=2)
    
    print(f"\n✅ Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
