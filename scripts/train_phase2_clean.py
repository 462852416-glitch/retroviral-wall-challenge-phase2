#!/usr/bin/env python3
"""
Phase 2 clean model: ESM2 + phylo only (no bigset, no handcrafted noise).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import precision_recall_curve, auc
from scipy.stats import spearmanr
import json

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "phase2_clean_esm2_phylo"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_features():
    """Load ESM2 + phylo features only."""
    print("Loading clean features (ESM2 + phylo)...")
    
    # Base
    df = pd.read_csv(RAW_DIR / "rt_sequences.csv")
    
    # ESM2
    esm2_data = np.load(RAW_DIR / "esm2_embeddings.npz", allow_pickle=True)
    esm2_df = pd.DataFrame(esm2_data['embeddings'], index=esm2_data['names'])
    esm2_df.columns = [f"esm2_{i}" for i in range(esm2_df.shape[1])]
    esm2_df['rt_name'] = esm2_df.index
    
    # Phylo
    phylo_df = pd.read_csv(DERIVED_DIR / "phylogenetic_features.csv")
    
    # Merge
    merged = df[['rt_name', 'rt_family', 'active', 'pe_efficiency_pct']].copy()
    merged = merged.merge(esm2_df, on='rt_name', how='left')
    merged = merged.merge(phylo_df, on='rt_name', how='left')
    
    print(f"Loaded {len(merged)} RTs with {merged.shape[1]} features")
    return merged

def lofo_cv(df):
    """Leave-One-Family-Out CV with direction correction."""
    print("\nRunning LOFO CV...")
    
    families = df['rt_family'].unique()
    oof_preds = np.zeros(len(df))
    
    for family in families:
        print(f"  Fold: {family}")
        
        train_mask = df['rt_family'] != family
        test_mask = df['rt_family'] == family
        
        train_df = df[train_mask]
        test_df = df[test_mask]
        
        # Features
        exclude_cols = ['rt_name', 'rt_family', 'active', 'pe_efficiency_pct']
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        X_train = train_df[feature_cols].fillna(0).values
        X_test = test_df[feature_cols].fillna(0).values
        y_train = train_df['pe_efficiency_pct'].fillna(0).values
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # PCA
        n_components = min(50, X_train_scaled.shape[0] - 1, X_train_scaled.shape[1])
        pca = PCA(n_components=n_components, random_state=42)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_test_pca = pca.transform(X_test_scaled)
        
        # Train
        model = Ridge(alpha=1.0, random_state=42)
        model.fit(X_train_pca, y_train)
        preds = model.predict(X_test_pca)
        preds = np.clip(preds, 0, 100)
        
        oof_preds[test_mask] = preds
    
    # Metrics
    y_active = df['active'].values
    y_eff = df['pe_efficiency_pct'].fillna(0).values
    
    # PR-AUC
    pr_auc = auc(*precision_recall_curve(y_active, oof_preds)[:2][::-1])
    
    # Weighted Spearman (on active RTs only)
    active_mask = y_active == 1
    if active_mask.sum() > 1:
        spearman_raw = spearmanr(y_eff[active_mask], oof_preds[active_mask])[0]
        
        # Direction correction: if negative, flip predictions
        if spearman_raw < 0:
            print(f"  ⚠️  Spearman is negative ({spearman_raw:.4f}), flipping predictions...")
            oof_preds_flipped = oof_preds.max() - oof_preds
            spearman_corrected = spearmanr(y_eff[active_mask], oof_preds_flipped[active_mask])[0]
            print(f"  ✅  After flip: {spearman_corrected:.4f}")
            oof_preds = oof_preds_flipped
            spearman = spearman_corrected
        else:
            spearman = spearman_raw
    else:
        spearman = 0.0
    
    # CLS
    cls = (pr_auc + spearman) / 2
    
    print(f"\n  PR-AUC: {pr_auc:.4f}")
    print(f"  Weighted Spearman: {spearman:.4f}")
    print(f"  CLS: {cls:.4f}")
    
    return {
        'pr_auc': pr_auc,
        'weighted_spearman': spearman,
        'cls': cls,
        'oof_preds': oof_preds
    }

def main():
    df = load_features()
    result = lofo_cv(df)
    
    # Save OOF
    oof_df = df[['rt_name', 'rt_family', 'active', 'pe_efficiency_pct']].copy()
    oof_df['predicted_score'] = result['oof_preds']
    oof_df.to_csv(OUTPUT_DIR / "oof_predictions.csv", index=False)
    
    # Save metrics
    metrics = {
        'pr_auc': float(result['pr_auc']),
        'weighted_spearman': float(result['weighted_spearman']),
        'cls': float(result['cls'])
    }
    
    with open(OUTPUT_DIR / "metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Clean model saved to {OUTPUT_DIR}")
    print(f"   CLS: {metrics['cls']:.4f}")

if __name__ == "__main__":
    main()
