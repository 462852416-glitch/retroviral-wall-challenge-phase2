#!/usr/bin/env python3
"""
Expand UniProt RT bigset with MMseqs2 clustering.

Strategy:
1. Download more RT sequences from UniProt (broader query)
2. Cluster with MMseqs2 to find RT subtypes
3. Extract cluster centroids as prototypes
4. Compute similarity features for each RT to these prototypes
"""

import subprocess
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
DERIVED_DIR = DATA_DIR / "derived"
DERIVED_DIR.mkdir(exist_ok=True)

def download_uniprot_rts(output_fasta: Path, max_seqs: int = 10000):
    """
    Download RT sequences from UniProt.
    
    Query: reverse transcriptase OR RNA-directed DNA polymerase
    """
    print(f"Downloading up to {max_seqs} RT sequences from UniProt...")
    
    import urllib.request
    import urllib.parse
    
    # UniProt REST API query
    query = "(reverse transcriptase) OR (RNA-directed DNA polymerase)"
    params = {
        "query": query,
        "format": "fasta",
        "size": str(max_seqs)
    }
    url = f"https://rest.uniprot.org/uniprotkb/stream?{urllib.parse.urlencode(params)}"
    
    print(f"Fetching from: {url[:100]}...")
    urllib.request.urlretrieve(url, output_fasta)
    
    # Count sequences
    n_seqs = sum(1 for _ in SeqIO.parse(output_fasta, "fasta"))
    print(f"Downloaded {n_seqs} sequences to {output_fasta}")
    return n_seqs

def run_mmseqs2_cluster(input_fasta: Path, output_dir: Path, 
                        min_seq_id: float = 0.5, coverage: float = 0.8):
    """
    Cluster sequences with MMseqs2.
    
    Args:
        min_seq_id: Minimum sequence identity (0.5 = 50%)
        coverage: Minimum coverage (0.8 = 80%)
    """
    print(f"Running MMseqs2 clustering (min_id={min_seq_id}, cov={coverage})...")
    
    output_dir.mkdir(exist_ok=True)
    
    # Create MMseqs2 database
    db_path = output_dir / "seqDB"
    cmd = ["mmseqs", "createdb", str(input_fasta), str(db_path)]
    subprocess.run(cmd, check=True)
    
    # Cluster
    cluster_path = output_dir / "clusterDB"
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    
    cmd = [
        "mmseqs", "cluster",
        str(db_path), str(cluster_path), str(tmp_dir),
        "--min-seq-id", str(min_seq_id),
        "-c", str(coverage),
        "--cov-mode", "0"  # bidirectional coverage
    ]
    subprocess.run(cmd, check=True)
    
    # Convert to TSV
    tsv_path = output_dir / "clusters.tsv"
    cmd = [
        "mmseqs", "createtsv",
        str(db_path), str(db_path), str(cluster_path), str(tsv_path)
    ]
    subprocess.run(cmd, check=True)
    
    print(f"Clustering complete. Results in {tsv_path}")
    return tsv_path

def extract_cluster_centroids(clusters_tsv: Path, input_fasta: Path, 
                               output_fasta: Path, min_cluster_size: int = 5):
    """
    Extract centroid sequences from clusters.
    
    Only keep clusters with >= min_cluster_size members.
    """
    print(f"Extracting cluster centroids (min_size={min_cluster_size})...")
    
    # Read clusters
    df = pd.read_csv(clusters_tsv, sep="\t", header=None, 
                     names=["centroid_id", "member_id"])
    
    # Count cluster sizes
    cluster_sizes = df.groupby("centroid_id").size()
    large_clusters = cluster_sizes[cluster_sizes >= min_cluster_size].index
    
    print(f"Found {len(large_clusters)} clusters with >= {min_cluster_size} members")
    
    # Load all sequences - handle UniProt format
    seq_dict = {}
    for record in SeqIO.parse(input_fasta, "fasta"):
        # Extract ID from UniProt header: >tr|A0A023H4K0|A0A023H4K0_DENV2 ...
        # MMseqs2 uses the middle part (A0A023H4K0)
        parts = record.id.split('|')
        if len(parts) >= 2:
            mmseqs_id = parts[1]  # Middle part
        else:
            mmseqs_id = record.id
        seq_dict[mmseqs_id] = record
    
    print(f"Loaded {len(seq_dict)} sequences from FASTA")
    
    # Extract centroids
    centroids = []
    missing = []
    for centroid_id in large_clusters:
        if centroid_id in seq_dict:
            record = seq_dict[centroid_id]
            record.description = f"cluster_size={cluster_sizes[centroid_id]}"
            centroids.append(record)
        else:
            missing.append(centroid_id)
    
    if missing:
        print(f"Warning: {len(missing)} centroid IDs not found in FASTA")
        if len(missing) <= 5:
            print(f"  Missing: {missing}")
    
    # Write centroids
    SeqIO.write(centroids, output_fasta, "fasta")
    print(f"Wrote {len(centroids)} centroids to {output_fasta}")
    
    return centroids, df

def compute_similarity_to_centroids(query_fasta: Path, centroid_fasta: Path,
                                     output_csv: Path):
    """
    Compute sequence similarity between queries and centroids using MMseqs2.
    """
    print("Computing similarity to centroids...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        
        # Create databases
        query_db = tmpdir / "queryDB"
        centroid_db = tmpdir / "centroidDB"
        
        subprocess.run(["mmseqs", "createdb", str(query_fasta), str(query_db)], check=True)
        subprocess.run(["mmseqs", "createdb", str(centroid_fasta), str(centroid_db)], check=True)
        
        # Search
        result_db = tmpdir / "resultDB"
        subprocess.run([
            "mmseqs", "search",
            str(query_db), str(centroid_db), str(result_db), str(tmpdir / "tmp"),
            "-s", "7.5",  # sensitivity
            "--max-seqs", "1000"
        ], check=True)
        
        # Convert to TSV
        result_tsv = tmpdir / "result.tsv"
        subprocess.run([
            "mmseqs", "convertalis",
            str(query_db), str(centroid_db), str(result_db), str(result_tsv),
            "--format-output", "query,target,pident,alnlen,qlen,tlen"
        ], check=True)
        
        # Parse results
        df = pd.read_csv(result_tsv, sep="\t", 
                         names=["query", "target", "pident", "alnlen", "qlen", "tlen"])
        
        # Compute normalized similarity score
        df["coverage"] = df["alnlen"] / df["qlen"]
        df["similarity"] = (df["pident"] / 100) * df["coverage"]
        
        # Pivot to wide format
        pivot = df.pivot_table(
            index="query", 
            columns="target", 
            values="similarity", 
            fill_value=0.0
        )
        
        pivot.to_csv(output_csv)
        print(f"Wrote similarity matrix to {output_csv}")
        
        return pivot

def main():
    # Step 1: Download sequences
    bigset_fasta = DERIVED_DIR / "uniprot_rt_bigset.fasta"
    if not bigset_fasta.exists():
        download_uniprot_rts(bigset_fasta, max_seqs=10000)
    else:
        n_seqs = sum(1 for _ in SeqIO.parse(bigset_fasta, "fasta"))
        print(f"Using existing bigset with {n_seqs} sequences")
    
    # Step 2: Cluster with MMseqs2
    cluster_dir = DERIVED_DIR / "mmseqs2_clusters"
    clusters_tsv = cluster_dir / "clusters.tsv"
    
    if not clusters_tsv.exists():
        clusters_tsv = run_mmseqs2_cluster(
            bigset_fasta, 
            cluster_dir,
            min_seq_id=0.5,  # 50% identity
            coverage=0.8      # 80% coverage
        )
    
    # Step 3: Extract centroids
    centroid_fasta = DERIVED_DIR / "rt_cluster_centroids.fasta"
    if not centroid_fasta.exists():
        centroids, cluster_df = extract_cluster_centroids(
            clusters_tsv, 
            bigset_fasta, 
            centroid_fasta,
            min_cluster_size=10  # Increased from 5 to get more robust clusters
        )
    
    # Step 4: Compute similarity for training RTs
    train_fasta = RAW_DIR / "rt_sequences.fasta"
    if not train_fasta.exists():
        # Convert CSV to FASTA
        df = pd.read_csv(RAW_DIR / "rt_sequences.csv")
        records = [
            SeqRecord(Seq(row["sequence"]), id=row["rt_name"], description="")
            for _, row in df.iterrows()
        ]
        SeqIO.write(records, train_fasta, "fasta")
    
    similarity_csv = DERIVED_DIR / "rt_to_centroid_similarity.csv"
    if not similarity_csv.exists():
        similarity_matrix = compute_similarity_to_centroids(
            train_fasta,
            centroid_fasta,
            similarity_csv
        )
    
    print("\n✅ Bigset expansion complete!")
    print(f"   Centroids: {centroid_fasta}")
    print(f"   Similarity matrix: {similarity_csv}")

if __name__ == "__main__":
    main()
