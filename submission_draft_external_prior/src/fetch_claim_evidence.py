#!/usr/bin/env python3
"""Fetch a compact PubMed evidence table for the external-prior rationale.

This is deliberately claim-level rather than per-RT exhaustive searching, because
per-RT exact-name searches are sparse and slow. The output supports the broad
biological assumptions behind the external prior.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

CLAIMS = [
    {
        "claim_id": "canonical_mmlv_prime_editor",
        "claim": "Prime editors use an engineered M-MLV reverse transcriptase scaffold.",
        "query": 'prime editing "M-MLV" reverse transcriptase',
    },
    {
        "claim_id": "prime_editor_rt_structure",
        "claim": "Prime editing activity depends on Cas9-nickase/RT/pegRNA structural context, not generic RT activity alone.",
        "query": 'structural basis prime editor reverse transcriptase pegRNA',
    },
    {
        "claim_id": "truncated_rt_pe",
        "claim": "RT truncation/engineering can change prime editor performance.",
        "query": 'truncated reverse transcriptase enhances prime editing',
    },
    {
        "claim_id": "ltr_retrotransposon_rt",
        "claim": "LTR retrotransposons such as Tf1/Ty3 encode functional reverse transcriptases, but are distant from M-MLV-like PE scaffolds.",
        "query": 'Tf1 Ty3 LTR retrotransposon reverse transcriptase',
    },
    {
        "claim_id": "groupII_intron_rt",
        "claim": "Group II introns encode reverse transcriptase/maturase proteins, a functional but distinct RT class.",
        "query": '"group II intron" "reverse transcriptase"',
    },
    {
        "claim_id": "retron_rt",
        "claim": "Retrons encode reverse transcriptases, but are a distinct bacterial RT class from canonical PE scaffolds.",
        "query": 'retron reverse transcriptase bacterial',
    },
    {
        "claim_id": "retroviral_rt_diversity",
        "claim": "Retroviral reverse transcriptases are diverse; M-MLV-like scaffold similarity is only a prior, not a guarantee of PE activity.",
        "query": 'retroviral reverse transcriptase diversity MMLV',
    },
]


def get_json(url: str, timeout: int = 25) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as fh:
        return json.loads(fh.read().decode("utf-8"))


def esearch(query: str, retmax: int = 3) -> tuple[int, list[str]]:
    params = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "retmax": retmax, "term": query})
    data = get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}")
    result = data.get("esearchresult", {})
    return int(result.get("count", 0)), list(result.get("idlist", []))


def esummary(ids: list[str]) -> list[dict[str, str]]:
    if not ids:
        return []
    params = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "id": ",".join(ids)})
    data = get_json(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?{params}")
    result = data.get("result", {})
    rows = []
    for pmid in ids:
        item = result.get(pmid, {})
        rows.append(
            {
                "pmid": pmid,
                "title": item.get("title", ""),
                "journal": item.get("fulljournalname", ""),
                "pubdate": item.get("pubdate", ""),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-csv", type=Path, default=Path("data/curated/external_prior_claim_evidence.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("outputs/external_prior_blend/evidence_report.md"))
    args = parser.parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for claim in CLAIMS:
        count, ids = esearch(claim["query"], retmax=3)
        time.sleep(0.34)
        summaries = esummary(ids)
        time.sleep(0.34)
        if not summaries:
            rows.append({**claim, "pubmed_count": count, "pmid": "", "title": "", "journal": "", "pubdate": ""})
        for item in summaries:
            rows.append({**claim, "pubmed_count": count, **item})
        print(claim["claim_id"], count, ids)

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)

    lines = ["# External Prior — Claim-Level PubMed Evidence", ""]
    lines.append("This is a compact audit table for the broad assumptions used by the curated prior. It is not a complete systematic review.")
    lines.append("")
    for claim_id, g in df.groupby("claim_id", sort=False):
        first = g.iloc[0]
        lines.append(f"## {claim_id}")
        lines.append("")
        lines.append(f"- Claim: {first['claim']}")
        lines.append(f"- Query: `{first['query']}`")
        lines.append(f"- PubMed count: `{int(first['pubmed_count'])}`")
        lines.append("- Top hits:")
        for _, row in g.iterrows():
            if str(row.get("pmid", "")):
                lines.append(f"  - PMID:{row['pmid']} — {row['title']} ({row['journal']}, {row['pubdate']})")
        lines.append("")
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved -> {args.output_csv}")
    print(f"saved -> {args.output_md}")


if __name__ == "__main__":
    main()
