#!/usr/bin/env python3
"""Fetch lightweight PubMed evidence counts for external-prior audit.

This script does not change model scores. It adds transparent search evidence to
`data/curated/external_prior_seed.csv`, making it easier to see which priors are
well-supported by easily-findable literature and which are mainly heuristic.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


def clean_name(rt_name: str) -> str:
    return rt_name.replace("-RT", "").replace("_RT", "")


def esearch(term: str, retmax: int = 3) -> tuple[int, list[str]]:
    params = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "retmax": retmax, "term": term})
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
    with urllib.request.urlopen(url, timeout=25) as fh:
        data = json.loads(fh.read().decode("utf-8"))
    res = data.get("esearchresult", {})
    return int(res.get("count", 0)), list(res.get("idlist", []))


def esummary(ids: list[str]) -> list[str]:
    if not ids:
        return []
    params = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "id": ",".join(ids)})
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{params}"
    with urllib.request.urlopen(url, timeout=25) as fh:
        data = json.loads(fh.read().decode("utf-8"))
    result = data.get("result", {})
    titles = []
    for pmid in ids:
        item = result.get(pmid, {})
        title = item.get("title")
        if title:
            titles.append(f"PMID:{pmid} {title}")
    return titles


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior", type=Path, default=Path("data/curated/external_prior_seed.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_prior_pubmed_audit.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.prior)
    rows = []
    for _, row in df.iterrows():
        rt = str(row["rt_name"])
        name = clean_name(rt)
        # Keep queries simple and transparent; exact names often have sparse hits.
        q_prime = f'("{name}" OR "{rt}") AND "prime editing"'
        q_rt = f'("{name}" OR "{rt}") AND "reverse transcriptase"'
        try:
            prime_count, prime_ids = esearch(q_prime)
            time.sleep(0.34)
            rt_count, rt_ids = esearch(q_rt)
            time.sleep(0.34)
            titles = esummary(prime_ids or rt_ids)
            time.sleep(0.34)
        except Exception as exc:  # keep audit robust
            prime_count, rt_count, titles = -1, -1, [f"ERROR: {exc}"]
        rec = row.to_dict()
        rec.update(
            {
                "pubmed_prime_editing_count": prime_count,
                "pubmed_reverse_transcriptase_count": rt_count,
                "pubmed_top_titles": " || ".join(titles[:3]),
                "pubmed_prime_query": q_prime,
                "pubmed_rt_query": q_rt,
            }
        )
        rows.append(rec)
        print(rt, prime_count, rt_count)

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"saved -> {args.output}")


if __name__ == "__main__":
    main()
