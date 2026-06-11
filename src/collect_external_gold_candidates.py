#!/usr/bin/env python3
"""Collect literature candidates for an external RT / prime-editing gold set.

This script does not claim labels automatically.  It searches EuropePMC with a
small set of high-recall queries and writes a triage table.  Human review should
then decide whether a paper contains comparable RT-level prime-editing activity
labels, weak family-level evidence, or only background/review information.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


QUERIES = {
    "prime_editing_rt_variant": '"prime editing" "reverse transcriptase" variant',
    "prime_editor_rt_engineering": '"prime editor" "reverse transcriptase" engineering',
    "PE2_PEmax_RT": 'PE2 PEmax "reverse transcriptase"',
    "alternative_RT_prime_editing": '"prime editing" "alternative reverse transcriptase"',
    "Tf1_prime_editing": 'Tf1 "prime editing" "reverse transcriptase"',
    "MMLV_RT_mutations_prime_editor": '"M-MLV" "reverse transcriptase" "prime editor" mutations',
    "retron_prime_editing_RT": 'retron "prime editing" "reverse transcriptase"',
    "groupII_prime_editing_RT": '"group II intron" "prime editing" "reverse transcriptase"',
}


def epmc_search(query: str, page_size: int = 25) -> list[dict]:
    url = (
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?"
        + urllib.parse.urlencode({"query": query, "format": "json", "pageSize": page_size})
    )
    with urllib.request.urlopen(url, timeout=30) as fh:
        payload = json.loads(fh.read().decode("utf-8"))
    return payload.get("resultList", {}).get("result", [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_gold_literature_candidates.csv"))
    parser.add_argument("--page-size", type=int, default=20)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, str]] = set()
    rows: list[dict] = []
    for query_name, query in QUERIES.items():
        try:
            results = epmc_search(query, page_size=args.page_size)
        except Exception as exc:  # pragma: no cover - network dependent
            rows.append(
                {
                    "query_name": query_name,
                    "query": query,
                    "source": "ERROR",
                    "id": "",
                    "pmid": "",
                    "pmcid": "",
                    "doi": "",
                    "title": f"SEARCH_ERROR: {exc}",
                    "authorString": "",
                    "journalTitle": "",
                    "pubYear": "",
                    "isOpenAccess": "",
                    "hasSuppl": "",
                    "triage_label": "",
                    "candidate_value": "",
                    "notes": "",
                }
            )
            continue
        for r in results:
            key = (str(r.get("source", "")), str(r.get("id", "")))
            if key in seen:
                continue
            seen.add(key)
            title = str(r.get("title", ""))
            low = title.lower()
            if "review" in str(r.get("pubType", "")).lower() or "review" in low:
                triage = "background_review"
            elif "tf1" in low or "alternative" in low or "engineer" in low or "variant" in low:
                triage = "priority_manual_review"
            else:
                triage = "manual_review"
            rows.append(
                {
                    "query_name": query_name,
                    "query": query,
                    "source": r.get("source", ""),
                    "id": r.get("id", ""),
                    "pmid": r.get("pmid", ""),
                    "pmcid": r.get("pmcid", ""),
                    "doi": r.get("doi", ""),
                    "title": title,
                    "authorString": r.get("authorString", ""),
                    "journalTitle": r.get("journalTitle", ""),
                    "pubYear": r.get("pubYear", ""),
                    "isOpenAccess": r.get("isOpenAccess", ""),
                    "hasSuppl": r.get("hasSuppl", ""),
                    "triage_label": triage,
                    "candidate_value": "",
                    "notes": "",
                }
            )
        time.sleep(0.2)

    fieldnames = [
        "query_name",
        "query",
        "source",
        "id",
        "pmid",
        "pmcid",
        "doi",
        "title",
        "authorString",
        "journalTitle",
        "pubYear",
        "isOpenAccess",
        "hasSuppl",
        "triage_label",
        "candidate_value",
        "notes",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} unique candidate papers -> {args.output}")


if __name__ == "__main__":
    main()
