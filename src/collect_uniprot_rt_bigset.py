#!/usr/bin/env python3
"""Collect a broad UniProt reverse-transcriptase sequence set.

This is the first pass of the "large RT universe" idea: collect many RT-like
proteins from UniProt, deduplicate exact sequences, and add lightweight family
annotations.  The output is intentionally label-free; PE-specific labels are
added later from Doman / PE literature.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "rt_bigset"

AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYBXZUO]+$")


def infer_family(text: str) -> str:
    t = text.lower()
    if "retron" in t:
        return "Retron"
    if "group ii" in t or "group-ii" in t or "groupii" in t:
        return "Group_II_Intron"
    if "telomerase" in t:
        return "Telomerase"
    if "crispr" in t or "cas1" in t:
        return "CRISPR-associated"
    if "line-1" in t or "line1" in t or "non-ltr" in t:
        return "LINE_or_nonLTR"
    if "ltr" in t or "retrotransposon" in t or "gypsy" in t or "copia" in t or "ty1" in t or "ty3" in t:
        return "LTR_Retrotransposon"
    if "retrovirus" in t or "retroviral" in t or "pol polyprotein" in t or "gag-pol" in t:
        return "Retroviral"
    return "Unclassified_RT"


def parse_tsv(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    return list(reader)


def next_link(headers) -> str | None:
    link = headers.get("Link") or headers.get("link")
    if not link:
        return None
    # Do not split on comma: UniProt's Link URL contains a comma-separated
    # fields= parameter.  Just find the URL immediately followed by rel=next.
    m = re.search(r"<([^>]+)>\s*;\s*rel=\"next\"", link)
    if m:
        return m.group(1)
    return None


def fetch_uniprot(query: str, max_records: int, size: int, sleep_s: float) -> list[dict[str, str]]:
    fields = "accession,id,protein_name,organism_name,lineage,length,reviewed,sequence,xref_pfam,xref_interpro"
    url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode(
        {"query": query, "fields": fields, "format": "tsv", "size": str(size)}
    )
    rows: list[dict[str, str]] = []
    page = 0
    while url and len(rows) < max_records:
        page += 1
        req = Request(url, headers={"User-Agent": "openclaw-retroviral-wall-rt-bigset/0.1"})
        with urlopen(req, timeout=90) as resp:
            text = resp.read().decode("utf-8", "replace")
            chunk = parse_tsv(text)
            rows.extend(chunk)
            url = next_link(resp.headers)
        print(f"page={page} fetched={len(rows)}")
        if sleep_s > 0:
            time.sleep(sleep_s)
    return rows[:max_records]


def clean_rows(rows: list[dict[str, str]]) -> pd.DataFrame:
    norm = []
    seen_hash: set[str] = set()
    for r in rows:
        seq = str(r.get("Sequence", "")).strip().upper().replace(" ", "")
        if not seq or not AA_RE.match(seq):
            continue
        if len(seq) < 150 or len(seq) > 2500:
            continue
        h = hashlib.sha256(seq.encode()).hexdigest()[:20]
        if h in seen_hash:
            continue
        seen_hash.add(h)
        text = " ".join(
            str(r.get(k, ""))
            for k in ["Entry Name", "Protein names", "Organism", "Taxonomic lineage", "Pfam", "InterPro"]
        )
        norm.append(
            {
                "uniprot_accession": r.get("Entry", ""),
                "entry_name": r.get("Entry Name", ""),
                "protein_names": r.get("Protein names", ""),
                "organism": r.get("Organism", ""),
                "lineage": r.get("Taxonomic lineage", ""),
                "length": len(seq),
                "reviewed": r.get("Reviewed", ""),
                "pfam": r.get("Pfam", ""),
                "interpro": r.get("InterPro", ""),
                "sequence": seq,
                "seq_hash": h,
                "inferred_rt_family": infer_family(text),
            }
        )
    return pd.DataFrame(norm)


def write_fasta(df: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            header = f">{r['uniprot_accession']}|{r['entry_name']}|{r['inferred_rt_family']}|len={r['length']}"
            f.write(header + "\n")
            seq = str(r["sequence"])
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-records", type=int, default=5000)
    ap.add_argument("--size", type=int, default=500)
    ap.add_argument("--sleep", type=float, default=0.15)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out_csv = OUT / "uniprot_rt_bigset.csv"
    raw_csv = OUT / "uniprot_rt_bigset_raw.csv"
    out_fasta = OUT / "uniprot_rt_bigset.fasta"
    if out_csv.exists() and not args.force:
        print(f"exists -> {out_csv}; use --force to refetch")
        print(pd.read_csv(out_csv).head().to_string(index=False))
        return

    query = (
        '(protein_name:"reverse transcriptase" OR ec:2.7.7.49 OR xref:PF00078 OR xref:PF07727 OR xref:PF13456) '
        'AND length:[150 TO 2500]'
    )
    rows = fetch_uniprot(query, args.max_records, args.size, args.sleep)
    pd.DataFrame(rows).to_csv(raw_csv, index=False)
    df = clean_rows(rows)
    df.to_csv(out_csv, index=False)
    write_fasta(df, out_fasta)

    summary = df.groupby("inferred_rt_family").size().sort_values(ascending=False).reset_index(name="n")
    summary.to_csv(OUT / "uniprot_rt_bigset_family_summary.csv", index=False)
    print(f"raw rows -> {len(rows)}")
    print(f"dedup clean rows -> {len(df)}")
    print(summary.to_string(index=False))
    print(f"saved -> {out_csv}")
    print(f"fasta -> {out_fasta}")


if __name__ == "__main__":
    main()
