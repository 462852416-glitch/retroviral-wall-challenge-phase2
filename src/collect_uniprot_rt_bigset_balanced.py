#!/usr/bin/env python3
"""Collect a family-balanced UniProt RT bigset.

The default UniProt relevance order is biased (many telomerase/unclassified hits
and too few retron/group-II RTs).  This script runs several family-targeted
queries, merges and deduplicates them, producing a more useful unlabeled RT
universe for similarity / semi-supervised experiments.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from collect_uniprot_rt_bigset import fetch_uniprot, clean_rows, write_fasta

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "rt_bigset_balanced"

QUERIES = {
    "general_pf00078": '(protein_name:"reverse transcriptase" OR ec:2.7.7.49 OR xref:PF00078 OR xref:PF07727 OR xref:PF13456) AND length:[150 TO 2500]',
    "retron": 'retron AND (protein_name:"reverse transcriptase" OR xref:PF00078) AND length:[150 TO 2500]',
    "group_ii": '"group II intron" AND (protein_name:"reverse transcriptase" OR xref:PF00078) AND length:[150 TO 2500]',
    "ltr_retrotransposon": '(gypsy OR copia OR Ty1 OR Ty3 OR retrotransposon) AND (protein_name:"reverse transcriptase" OR xref:PF00078) AND length:[150 TO 2500]',
    "crispr_cas_rt": '(CRISPR OR Cas1) AND (protein_name:"reverse transcriptase" OR xref:PF00078) AND length:[150 TO 2500]',
    "retroviral": '(retroviral OR retrovirus OR gag-pol OR pol) AND (protein_name:"reverse transcriptase" OR ec:2.7.7.49 OR xref:PF00078) AND length:[150 TO 2500]',
    "line_nonltr": '(LINE OR non-LTR OR L1 OR ORF2) AND (protein_name:"reverse transcriptase" OR xref:PF00078) AND length:[150 TO 2500]',
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-query", type=int, default=1200)
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "uniprot_rt_bigset_balanced.csv"
    if out_csv.exists() and not args.force:
        print(f"exists -> {out_csv}; use --force to refetch")
        print(pd.read_csv(out_csv).head().to_string(index=False))
        return

    all_frames = []
    raw_frames = []
    for label, query in QUERIES.items():
        print(f"\n=== query {label} ===")
        rows = fetch_uniprot(query, args.max_per_query, args.size, args.sleep)
        raw = pd.DataFrame(rows)
        raw["source_query"] = label
        raw_frames.append(raw)
        clean = clean_rows(rows)
        clean["source_query"] = label
        all_frames.append(clean)
        print(f"{label}: raw={len(raw)} clean={len(clean)}")

    raw_all = pd.concat(raw_frames, ignore_index=True)
    raw_all.to_csv(OUT / "uniprot_rt_bigset_balanced_raw.csv", index=False)
    df = pd.concat(all_frames, ignore_index=True)
    df = df.drop_duplicates("seq_hash", keep="first").reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    write_fasta(df, OUT / "uniprot_rt_bigset_balanced.fasta")
    fam = df.groupby("inferred_rt_family").size().sort_values(ascending=False).reset_index(name="n")
    fam.to_csv(OUT / "uniprot_rt_bigset_balanced_family_summary.csv", index=False)
    qsum = df.groupby("source_query").size().sort_values(ascending=False).reset_index(name="dedup_n")
    qsum.to_csv(OUT / "uniprot_rt_bigset_balanced_query_summary.csv", index=False)
    print("\n=== final ===")
    print(f"raw rows={len(raw_all)} dedup clean={len(df)}")
    print(fam.to_string(index=False))
    print(qsum.to_string(index=False))
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
