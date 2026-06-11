#!/usr/bin/env python3
"""
Hybrid v6 Model: Combine v4 Doman prior + v6 biochemical features

Strategy:
1. Load v4 predictions (Doman-based external prior)
2. Load v6 biochemical features
3. Train ML model to predict RESIDUALS (true - v4_pred)
4. Final prediction = v4_pred + residual_pred
5. Focus residual model on low-activity positives where v4 is uncertain

This should preserve v4's strong performance while adding biochemical refinement.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import spearmanr
import json

# Paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

def weighted_spearman(y_true, y_pred, weights=None):
    """Calculate weighted Spearman correlation"""
    if weights is None:
        weights = np.ones(len(y_true))
    
    # Rank both arrays
    rank_true = pd.Series(y_true).rank(method='average').values
    rank_pred = pd.Series(y_pred).rank(method='average').values
    
    # Weighted correlation
    w_mean_true = np.average(rank_true, weights=weights)
    w_mean_pred = np.average(rank_pred, weights=weights)
    
    cov = np.average((rank_true - w_mean_true) * (rank_pred - w_mean_pred), weights=weights)
    std_true = np.sqrt(np.average((rank_true - w_mean_true)**2, weights=weights))
    std_pred = np.sqrt(np.average((rank_pred - w_mean_pred)**2, weights=weights))
    
    return cov / (std_true * std_pred)

def load_v4_predictions():
    """Load v4 model predictions (Doman-based)"""
    # Try to find v4 submission or predictions
    v4_files = [
        DATA_DIR / "submissions" / "submission_v4.csv",
        DATA_DIR / "processed" / "v4_predictions.csv",
        OUTPUTS_DIR / "v4_predictions.csv"
    ]
    
    for f in v4_files:
        if f.exists():
            print(f"✓ Found v4 predictions: {f}")
            df = pd.read_csv(f)
            return df
    
    print("⚠ v4 predictions not found, will use Doman evidence as proxy")
    return None

def load_v6_features():
    """Load v6 biochemical features"""
    X = pd.read_csv(DATA_DIR / "processed" / "X_features_v6.csv")
    y = pd.read_csv(DATA_DIR / "processed" / "y_labels_v6.csv")
    metadata = pd.read_csv(DATA_DIR / "processed" / "feature_metadata_v6.csv")
    
    return X, y, metadata

def create_sample_weights(y, metadata):
    """
    Create sample weights emphasizing low-activity positives
    where v4 is most uncertain
    """
    weights = np.ones(len(y))
    
    # Emphasize low-activity positives (0.5% - 5%)
    low_positive_mask = (y['pe_efficiency_pct'] > 0) & (y['pe_efficiency_pct'] <= 5)
    weights[low_positive_mask] = 3.0
    
    # Medium positives (5% - 20%)
    medium_positive_mask = (y['pe_efficiency_pct'] > 5) & (y['pe_efficiency_pct'] <= 20)
    weights[medium_positive_mask] = 2.0
    
    # High positives and negatives get normal weight
    
    return weights

def train_residual_model(X, y_residual, sample_weights, family_col):
    """
    Train model to predict residuals (true - v4_pred)
    using LOFO CV
    """
    families = X[family_col].unique()
    results = []
    
    models = {
        'Ridge': Ridge(alpha=1.0),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    }
    
    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {model_name} (LOFO CV)")
        print(f"{'='*60}")
        
        fold_results = []
        
        for test_family in families:
            # Split
            test_mask = X[family_col] == test_family
            train_mask = ~test_mask
            
            X_train = X[train_mask].drop(columns=[family_col])
            X_test = X[test_mask].drop(columns=[family_col])
            y_train = y_residual[train_mask]
            y_test = y_residual[test_mask]
            w_train = sample_weights[train_mask]
            w_test = sample_weights[test_mask]
            
            if len(X_test) == 0:
                continue
            
            # Train
            model.fit(X_train, y_train, sample_weight=w_train)
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Metrics
            rmse = np.sqrt(mean_squared_error(y_test, y_pred, sample_weight=w_test))
            r2 = r2_score(y_test, y_pred, sample_weight=w_test)
            
            fold_results.append({
                'family': str(test_family),
                'n_test': len(X_test),
                'rmse': rmse,
                'r2': r2
            })
            
            print(f"  {str(test_family):30s} | n={len(X_test):2d} | RMSE={rmse:.3f} | R²={r2:.3f}")
        
        # Average metrics
        avg_rmse = np.mean([r['rmse'] for r in fold_results])
        avg_r2 = np.mean([r['r2'] for r in fold_results])
        
        print(f"\n  Average: RMSE={avg_rmse:.3f} | R²={avg_r2:.3f}")
        
        results.append({
            'model': model_name,
            'avg_rmse': avg_rmse,
            'avg_r2': avg_r2,
            'fold_results': fold_results
        })
    
    return results

def main():
    print("="*80)
    print("Hybrid v6 Model: v4 Doman Prior + v6 Biochemical Features")
    print("="*80)
    
    # Load data
    print("\n[1/5] Loading data...")
    v4_preds = load_v4_predictions()
    X, y, metadata = load_v6_features()
    
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    
    # If v4 predictions exist, calculate residuals
    if v4_preds is not None:
        # Merge v4 predictions with current data
        # Assuming v4_preds has columns: rt_name, predicted_pe_efficiency
        merged = y.merge(v4_preds, on='rt_name', how='left')
        
        if 'predicted_pe_efficiency' in merged.columns:
            y_residual = merged['pe_efficiency_pct'] - merged['predicted_pe_efficiency']
            print(f"\n  ✓ Calculated residuals: mean={y_residual.mean():.3f}, std={y_residual.std():.3f}")
        else:
            print("\n  ⚠ v4 predictions format unexpected, using raw y as target")
            y_residual = y['pe_efficiency_pct'].values
    else:
        # Fallback: use Doman evidence as proxy for v4
        print("\n  Using Doman evidence as v4 proxy...")
        
        # Load Doman evidence
        doman_evidence = pd.read_csv(DATA_DIR / "curated" / "doman_2023_table_s1_rt_screen_evidence.csv")
        
        # Simple v4 proxy: if in Doman positive list, predict 10%, else 0%
        merged = y.merge(doman_evidence[['rt_name', 'doman_detectable_pe_activity']], on='rt_name', how='left')
        merged['doman_detectable_pe_activity'] = merged['doman_detectable_pe_activity'].fillna(False)
        
        v4_proxy = merged['doman_detectable_pe_activity'].astype(float) * 10.0  # Simple proxy
        y_residual = y['pe_efficiency_pct'].values - v4_proxy.values
        
        print(f"  ✓ Created v4 proxy from Doman: mean residual={y_residual.mean():.3f}")
    
    # Create sample weights
    print("\n[2/5] Creating sample weights...")
    sample_weights = create_sample_weights(y, metadata)
    print(f"  Low-positive weight: 3.0 (n={np.sum(sample_weights == 3.0)})")
    print(f"  Medium-positive weight: 2.0 (n={np.sum(sample_weights == 2.0)})")
    print(f"  Normal weight: 1.0 (n={np.sum(sample_weights == 1.0)})")
    
    # Train residual models
    print("\n[3/5] Training residual models...")
    
    # Find family column
    family_cols = [c for c in X.columns if 'family_' in c.lower() or c == 'rt_family']
    if family_cols:
        family_col = family_cols[0]
    else:
        # Create family from metadata
        X = X.merge(metadata[['rt_name', 'rt_family']], on='rt_name', how='left')
        family_col = 'rt_family'
    
    results = train_residual_model(X, y_residual, sample_weights, family_col)
    
    # Save results
    print("\n[4/5] Saving results...")
    output_file = OUTPUTS_DIR / "v6_hybrid_residual_results.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  ✓ Saved to {output_file}")
    
    # Train final full model with best architecture
    print("\n[5/5] Training final hybrid model...")
    best_model_name = min(results, key=lambda x: x['avg_rmse'])['model']
    print(f"  Best residual model: {best_model_name}")
    
    if best_model_name == 'GradientBoosting':
        final_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    elif best_model_name == 'RandomForest':
        final_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    else:
        final_model = Ridge(alpha=1.0)
    
    X_train = X.drop(columns=[family_col, 'rt_name'], errors='ignore')
    final_model.fit(X_train, y_residual, sample_weight=sample_weights)
    
    # Predict residuals
    residual_pred = final_model.predict(X_train)
    
    # Combine with v4 predictions
    if v4_preds is not None and 'predicted_pe_efficiency' in merged.columns:
        final_pred = merged['predicted_pe_efficiency'].values + residual_pred
    else:
        final_pred = v4_proxy.values + residual_pred
    
    # Clip to valid range
    final_pred = np.clip(final_pred, 0, 100)
    
    # Calculate final metrics
    y_true = y['pe_efficiency_pct'].values
    
    # Weighted Spearman
    ws = weighted_spearman(y_true, final_pred, weights=sample_weights)
    
    # Regular metrics
    rmse = np.sqrt(mean_squared_error(y_true, final_pred))
    r2 = r2_score(y_true, final_pred)
    
    print(f"\n{'='*80}")
    print(f"FINAL HYBRID MODEL PERFORMANCE")
    print(f"{'='*80}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²: {r2:.4f}")
    print(f"  Weighted Spearman: {ws:.4f}")
    print(f"{'='*80}")
    
    # Save final predictions
    output_df = pd.DataFrame({
        'rt_name': y['rt_name'],
        'true_pe_efficiency': y_true,
        'v4_prediction': v4_proxy.values if v4_preds is None else merged['predicted_pe_efficiency'].values,
        'residual_prediction': residual_pred,
        'final_prediction': final_pred
    })
    
    output_csv = DATA_DIR / "processed" / "v6_hybrid_predictions.csv"
    output_df.to_csv(output_csv, index=False)
    print(f"\n✓ Saved final predictions to {output_csv}")
    
    print("\n✓ Hybrid v6 training complete!")

if __name__ == "__main__":
    main()
