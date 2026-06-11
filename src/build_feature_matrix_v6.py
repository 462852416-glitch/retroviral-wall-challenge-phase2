#!/usr/bin/env python3
"""
Build comprehensive feature matrix for v6 model training.
Integrates: base data + Lobster biochemistry + UniProt annotations + ESM2 embeddings
"""

import pandas as pd
import numpy as np
from pathlib import Path

def load_all_data():
    """Load all data sources"""
    print("Loading data sources...")
    
    # Base data
    rt_base = pd.read_csv('data/raw/rt_sequences.csv')
    print(f"✓ Base data: {len(rt_base)} RTs")
    
    # Lobster biochemistry
    lobster = pd.read_csv('data/external/lobster_rt_biochemistry.csv')
    print(f"✓ Lobster: {len(lobster)} RTs with biochemistry")
    
    # UniProt annotations
    uniprot = pd.read_csv('data/external/uniprot_rt_annotations.csv')
    print(f"✓ UniProt: {len(uniprot)} RTs with annotations")
    
    # Doman evidence
    doman = pd.read_csv('data/curated/doman_2023_table_s1_rt_screen_evidence.csv')
    print(f"✓ Doman: {len(doman)} RTs with screen evidence")
    
    return rt_base, lobster, uniprot, doman

def merge_features(rt_base, lobster, uniprot, doman):
    """Merge all features into one dataframe"""
    print("\nMerging features...")
    
    # Start with base
    df = rt_base.copy()
    
    # Standardize Lobster RT names (add -RT suffix to match base data)
    lobster_clean = lobster.copy()
    lobster_clean['rt_name'] = lobster_clean['RT_Name'].apply(lambda x: f"{x}-RT" if not x.endswith('-RT') else x)
    df = df.merge(lobster_clean, on='rt_name', how='left', suffixes=('', '_lobster'))
    print(f"✓ Merged Lobster: {df['Processivity_nt'].notna().sum()} RTs with processivity")
    
    # Merge UniProt
    df = df.merge(uniprot, on='rt_name', how='left', suffixes=('', '_uniprot'))
    print(f"✓ Merged UniProt: {df['uniprot_id'].notna().sum()} RTs with UniProt ID")
    
    # Merge Doman
    doman_clean = doman[['rt_name', 'doman_screen_index', 'doman_detectable_pe_activity']]
    df = df.merge(doman_clean, on='rt_name', how='left')
    print(f"✓ Merged Doman: {df['doman_detectable_pe_activity'].notna().sum()} RTs with Doman evidence")
    
    return df

def engineer_features(df):
    """Create derived features"""
    print("\nEngineering features...")
    
    # Convert processivity to numeric (handle qualitative descriptions)
    def parse_processivity(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip()
        
        # Try direct numeric conversion first
        try:
            return float(val_str)
        except:
            pass
        
        # Handle ranges (take midpoint)
        if '-' in val_str and not val_str.startswith('Low-') and not val_str.startswith('Ultra-'):
            parts = val_str.split('-')
            try:
                return (float(parts[0]) + float(parts[1])) / 2
            except:
                pass
        
        # Map qualitative to numeric estimates (based on literature)
        qualitative_map = {
            'Ultra-high (>2500nt)': 5000,
            'Very High (>2500nt)': 3000,
            'High (TPRT-specific)': 1000,
            'High': 800,
            'Moderate': 200,
            'Low-Moderate': 100,
            'Low': 30
        }
        
        return qualitative_map.get(val_str, np.nan)
    
    df['processivity_numeric'] = df['Processivity_nt'].apply(parse_processivity)
    df['processivity_log'] = np.log1p(df['processivity_numeric'].fillna(0))
    df['has_processivity_data'] = df['processivity_numeric'].notna().astype(int)
    
    # Parse fidelity (format: "1/X" or "X")
    def parse_fidelity(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val)
        if '/' in val_str:
            parts = val_str.split('/')
            if len(parts) == 2:
                try:
                    return float(parts[0]) / float(parts[1])
                except:
                    return np.nan
        try:
            return float(val_str)
        except:
            return np.nan
    
    df['fidelity_numeric'] = df['Fidelity_Error_Rate'].apply(parse_fidelity)
    df['fidelity_log'] = np.log1p(df['fidelity_numeric'].fillna(0))
    df['has_fidelity_data'] = df['fidelity_numeric'].notna().astype(int)
    
    # Parse Km (handle qualitative descriptions)
    def parse_km(val):
        if pd.isna(val):
            return np.nan
        val_str = str(val).strip()
        
        # Try direct numeric
        try:
            return float(val_str)
        except:
            pass
        
        # Map qualitative
        km_map = {
            'Low': 1.0,      # Low Km = high affinity
            'Moderate': 5.0,
            'High': 20.0     # High Km = low affinity
        }
        return km_map.get(val_str, np.nan)
    
    df['km_numeric'] = df['Km_dNTP_uM'].apply(parse_km)
    df['km_log'] = np.log1p(df['km_numeric'].fillna(0))
    df['has_km_data'] = df['km_numeric'].notna().astype(int)
    
    # Parse temperature (handle qualitative descriptions)
    def parse_temp(val):
        if pd.isna(val):
            return 37.0  # Default mammalian
        val_str = str(val).strip()
        
        # Try direct numeric
        try:
            return float(val_str)
        except:
            pass
        
        # Map qualitative
        temp_map = {
            'Mammalian (37C)': 37.0,
            'Moderate': 42.0,
            'Thermostable': 60.0
        }
        return temp_map.get(val_str, 37.0)
    
    df['optimal_temp'] = df['Optimal_Temp_C'].apply(parse_temp)
    df['temp_deviation'] = np.abs(df['optimal_temp'] - 37.0)
    
    # Domain features
    df['has_rt_domain'] = df['rt_domain'].notna().astype(int)
    df['has_rnase_h'] = df['rnase_h_domain'].notna().astype(int)
    df['has_active_sites'] = df['active_sites'].notna().astype(int)
    
    # Data quality tiers
    quality_map = {'High': 3, 'Medium': 2, 'Low': 1}
    df['data_quality_score'] = df['Data_Quality'].map(quality_map).fillna(0)
    
    # Family one-hot encoding
    family_dummies = pd.get_dummies(df['rt_family'], prefix='family')
    df = pd.concat([df, family_dummies], axis=1)
    
    print(f"✓ Created {len(family_dummies.columns)} family features")
    
    return df

def select_model_features(df):
    """Select features for modeling"""
    print("\nSelecting model features...")
    
    # Core features
    feature_cols = [
        # Sequence
        'protein_length_aa',
        
        # Biochemistry (with missingness indicators)
        'processivity_log', 'has_processivity_data',
        'fidelity_log', 'has_fidelity_data',
        'km_log', 'has_km_data',
        'optimal_temp', 'temp_deviation',
        
        # Structure
        'has_rt_domain', 'has_rnase_h', 'has_active_sites',
        
        # Data quality
        'data_quality_score',
        
        # Doman evidence
        'doman_screen_index',
    ]
    
    # Add family features
    family_cols = [col for col in df.columns if col.startswith('family_')]
    feature_cols.extend(family_cols)
    
    # Check availability
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]
    
    print(f"✓ {len(available_features)} features available")
    if missing_features:
        print(f"⚠ {len(missing_features)} features missing: {missing_features[:5]}")
    
    return available_features

def save_feature_matrix(df, feature_cols):
    """Save feature matrix and metadata"""
    print("\nSaving feature matrix...")
    
    # Full dataframe
    output_path = Path('data/processed/feature_matrix_v6.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✓ Saved full matrix: {output_path}")
    
    # Feature-only matrix
    X = df[feature_cols].copy()
    y_active = df['active'].copy()
    y_efficiency = df['pe_efficiency_pct'].copy()
    
    feature_only_path = Path('data/processed/X_features_v6.csv')
    X.to_csv(feature_only_path, index=False)
    print(f"✓ Saved feature matrix: {feature_only_path} ({X.shape})")
    
    # Labels
    pd.DataFrame({'rt_name': df['rt_name'], 'active': y_active, 'pe_efficiency_pct': y_efficiency}).to_csv(
        'data/processed/y_labels_v6.csv', index=False
    )
    print(f"✓ Saved labels")
    
    # Feature metadata
    feature_info = pd.DataFrame({
        'feature': feature_cols,
        'dtype': [X[col].dtype for col in feature_cols],
        'missing_count': [X[col].isna().sum() for col in feature_cols],
        'missing_pct': [X[col].isna().sum() / len(X) * 100 for col in feature_cols]
    })
    feature_info.to_csv('data/processed/feature_metadata_v6.csv', index=False)
    print(f"✓ Saved feature metadata")
    
    return X, y_active, y_efficiency

def main():
    print("="*60)
    print("Building Feature Matrix v6")
    print("="*60)
    
    # Load
    rt_base, lobster, uniprot, doman = load_all_data()
    
    # Merge
    df = merge_features(rt_base, lobster, uniprot, doman)
    
    # Engineer
    df = engineer_features(df)
    
    # Select
    feature_cols = select_model_features(df)
    
    # Save
    X, y_active, y_efficiency = save_feature_matrix(df, feature_cols)
    
    print("\n" + "="*60)
    print("✅ Feature matrix v6 complete!")
    print(f"   Shape: {X.shape}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Samples: {len(X)}")
    print(f"   Active RTs: {y_active.sum()}/{len(y_active)}")
    print("="*60)

if __name__ == '__main__':
    main()
