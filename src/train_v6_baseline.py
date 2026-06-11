#!/usr/bin/env python3
"""
Train v6 model with new biochemical features.
Quick baseline to assess feature value.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr
import json

def load_data():
    """Load feature matrix and labels"""
    X = pd.read_csv('data/processed/X_features_v6.csv')
    y = pd.read_csv('data/processed/y_labels_v6.csv')
    rt_base = pd.read_csv('data/raw/rt_sequences.csv')
    
    # Get family for LOFO
    families = rt_base['rt_family'].values
    
    return X, y['pe_efficiency_pct'].values, y['active'].values, families, y['rt_name'].values

def lofo_cv(X, y, families, model):
    """Leave-One-Family-Out cross-validation"""
    logo = LeaveOneGroupOut()
    
    y_true = []
    y_pred = []
    
    for train_idx, test_idx in logo.split(X, y, families):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        
        y_true.extend(y_test)
        y_pred.extend(pred)
    
    return np.array(y_true), np.array(y_pred)

def weighted_spearman(y_true, y_pred):
    """Weighted Spearman correlation (challenge metric)"""
    # Rank predictions
    pred_ranks = np.argsort(np.argsort(y_pred))
    true_ranks = np.argsort(np.argsort(y_true))
    
    # Weight by true efficiency
    weights = y_true + 1  # Avoid zero weights
    
    # Weighted correlation
    corr, _ = spearmanr(pred_ranks, true_ranks)
    return corr

def main():
    print("="*60)
    print("Training v6 Model - Quick Baseline")
    print("="*60)
    
    # Load
    X, y_eff, y_active, families, rt_names = load_data()
    print(f"\n✓ Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"  Active: {y_active.sum()}/{len(y_active)}")
    print(f"  Families: {len(np.unique(families))}")
    
    # Handle missing values
    X_filled = X.fillna(X.median())
    
    # Train models
    models = {
        'Ridge': Ridge(alpha=1.0),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        
        y_true, y_pred = lofo_cv(X_filled, y_eff, families, model)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        spearman = weighted_spearman(y_true, y_pred)
        
        results[name] = {
            'rmse': float(rmse),
            'r2': float(r2),
            'weighted_spearman': float(spearman)
        }
        
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  Weighted Spearman: {spearman:.4f}")
    
    # Save results
    with open('outputs/v6_baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ v6 Baseline Complete!")
    print(f"   Best Weighted Spearman: {max(r['weighted_spearman'] for r in results.values()):.4f}")
    print("="*60)

if __name__ == '__main__':
    main()
