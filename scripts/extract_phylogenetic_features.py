#!/usr/bin/env python3
"""
Extract phylogenetic features for RT sequences.

Features:
1. Distance to reference RTs (MMLV, Tf1, HIV-1)
2. Branch length from phylogenetic tree
3. Conservation scores
"""

import subprocess
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from Bio import SeqIO, AlignIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceCalculator, DistanceTreeConstructor
import warnings
warnings.filterwarnings('ignore')

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
DERIVED_DIR.mkdir(exist_ok=True)

# Reference RTs (known high performers)
REFERENCE_RTS = {
    "MMLV-RT": "baseline",      # Most common baseline
    "Tf1-RT": "best_wildtype",  # Best wild-type performer
    "HIV-1-RT": "retroviral"    # Well-studied retroviral
}

def prepare_sequences(input_csv: Path, output_fasta: Path):
    """Convert CSV to FASTA."""
    df = pd.read_csv(input_csv)
    
    records = []
    for _, row in df.iterrows():
        from Bio.SeqRecord import SeqRecord
        from Bio.Seq import Seq
        record = SeqRecord(
            Seq(row["sequence"]),
            id=row["rt_name"],
            description=""
        )
        records.append(record)
    
    SeqIO.write(records, output_fasta, "fasta")
    print(f"Wrote {len(records)} sequences to {output_fasta}")
    return records

def align_sequences_muscle(input_fasta: Path, output_aln: Path):
    """Align sequences with MUSCLE."""
    print("Aligning sequences with MUSCLE...")
    
    # Try muscle5 first, fall back to muscle
    try:
        cmd = ["muscle", "-align", str(input_fasta), "-output", str(output_aln)]
        subprocess.run(cmd, check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Fall back to older muscle syntax
        cmd = ["muscle", "-in", str(input_fasta), "-out", str(output_aln)]
        subprocess.run(cmd, check=True, capture_output=True)
    
    print(f"Alignment saved to {output_aln}")
    return output_aln

def build_phylogenetic_tree(alignment_file: Path, output_tree: Path):
    """Build phylogenetic tree using neighbor-joining."""
    print("Building phylogenetic tree...")
    
    # Read alignment
    alignment = AlignIO.read(alignment_file, "fasta")
    
    # Calculate distance matrix
    calculator = DistanceCalculator('identity')
    dm = calculator.get_distance(alignment)
    
    # Build tree
    constructor = DistanceTreeConstructor(calculator, 'nj')
    tree = constructor.build_tree(alignment)
    
    # Save tree
    Phylo.write(tree, output_tree, "newick")
    print(f"Tree saved to {output_tree}")
    
    return tree, dm

def extract_distance_features(distance_matrix, rt_names: list, reference_rts: dict):
    """Extract pairwise distances to reference RTs."""
    print("Extracting distance features...")
    
    # Get distance matrix as DataFrame
    dm_array = np.array([[distance_matrix[i, j] for j in range(len(rt_names))] 
                         for i in range(len(rt_names))])
    dm_df = pd.DataFrame(dm_array, index=rt_names, columns=rt_names)
    
    # Extract distances to references
    features = []
    for rt in rt_names:
        row = {"rt_name": rt}
        
        for ref_name, ref_label in reference_rts.items():
            if ref_name in dm_df.columns:
                row[f"dist_to_{ref_label}"] = dm_df.loc[rt, ref_name]
            else:
                row[f"dist_to_{ref_label}"] = np.nan
        
        # Average distance to all other RTs
        row["mean_dist_to_all"] = dm_df.loc[rt].mean()
        
        # Minimum distance (closest neighbor)
        other_dists = dm_df.loc[rt].drop(rt)
        row["min_dist_to_any"] = other_dists.min()
        
        features.append(row)
    
    df = pd.DataFrame(features)
    print(f"Extracted {len(df.columns)-1} distance features")
    return df

def extract_tree_features(tree, rt_names: list):
    """Extract tree-based features."""
    print("Extracting tree features...")
    
    features = []
    
    # Get all terminals
    terminals = {t.name: t for t in tree.get_terminals()}
    
    for rt in rt_names:
        if rt not in terminals:
            features.append({
                "rt_name": rt,
                "branch_length": np.nan,
                "depth_from_root": np.nan
            })
            continue
        
        terminal = terminals[rt]
        
        # Branch length
        branch_length = terminal.branch_length if terminal.branch_length else 0.0
        
        # Depth from root
        depth = tree.distance(tree.root, terminal)
        
        features.append({
            "rt_name": rt,
            "branch_length": branch_length,
            "depth_from_root": depth
        })
    
    df = pd.DataFrame(features)
    print(f"Extracted {len(df.columns)-1} tree features")
    return df

def compute_conservation_scores(alignment_file: Path, rt_names: list):
    """Compute per-sequence conservation scores."""
    print("Computing conservation scores...")
    
    alignment = AlignIO.read(alignment_file, "fasta")
    
    # Compute column-wise conservation (Shannon entropy)
    n_seqs = len(alignment)
    n_cols = alignment.get_alignment_length()
    
    conservation = []
    for i in range(n_cols):
        col = alignment[:, i]
        # Count amino acids
        from collections import Counter
        counts = Counter(col)
        # Remove gaps
        counts.pop('-', None)
        
        if sum(counts.values()) == 0:
            conservation.append(0.0)
            continue
        
        # Shannon entropy
        total = sum(counts.values())
        probs = [c / total for c in counts.values()]
        entropy = -sum(p * np.log2(p) for p in probs if p > 0)
        
        # Normalize (max entropy = log2(20) for 20 amino acids)
        max_entropy = np.log2(20)
        conservation.append(1.0 - entropy / max_entropy)
    
    conservation = np.array(conservation)
    
    # Per-sequence conservation score
    features = []
    for record in alignment:
        seq = str(record.seq)
        
        # Average conservation at non-gap positions
        non_gap_positions = [i for i, aa in enumerate(seq) if aa != '-']
        if non_gap_positions:
            avg_conservation = conservation[non_gap_positions].mean()
        else:
            avg_conservation = 0.0
        
        features.append({
            "rt_name": record.id,
            "avg_conservation": avg_conservation,
            "n_gaps": seq.count('-'),
            "gap_fraction": seq.count('-') / len(seq)
        })
    
    df = pd.DataFrame(features)
    print(f"Extracted {len(df.columns)-1} conservation features")
    return df

def main():
    # Prepare sequences
    input_csv = RAW_DIR / "rt_sequences.csv"
    input_fasta = DERIVED_DIR / "rt_sequences.fasta"
    
    if not input_fasta.exists():
        prepare_sequences(input_csv, input_fasta)
    
    # Align sequences
    alignment_file = DERIVED_DIR / "rt_sequences_aligned.fasta"
    if not alignment_file.exists():
        align_sequences_muscle(input_fasta, alignment_file)
    
    # Build tree
    tree_file = DERIVED_DIR / "rt_phylogenetic_tree.nwk"
    if not tree_file.exists():
        tree, dm = build_phylogenetic_tree(alignment_file, tree_file)
    else:
        alignment = AlignIO.read(alignment_file, "fasta")
        calculator = DistanceCalculator('identity')
        dm = calculator.get_distance(alignment)
        tree = Phylo.read(tree_file, "newick")
    
    # Get RT names
    df = pd.read_csv(input_csv)
    rt_names = df["rt_name"].tolist()
    
    # Extract features
    distance_features = extract_distance_features(dm, rt_names, REFERENCE_RTS)
    tree_features = extract_tree_features(tree, rt_names)
    conservation_features = compute_conservation_scores(alignment_file, rt_names)
    
    # Merge all features
    phylo_features = distance_features.merge(tree_features, on="rt_name")
    phylo_features = phylo_features.merge(conservation_features, on="rt_name")
    
    # Save
    output_csv = DERIVED_DIR / "phylogenetic_features.csv"
    phylo_features.to_csv(output_csv, index=False)
    
    print(f"\n✅ Phylogenetic features extracted!")
    print(f"   Output: {output_csv}")
    print(f"   Features: {list(phylo_features.columns)}")
    print(f"\nSample:")
    print(phylo_features.head())

if __name__ == "__main__":
    main()
