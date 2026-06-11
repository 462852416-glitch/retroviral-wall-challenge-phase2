#!/usr/bin/env python3
"""Expand literature candidates for RT-level prime-editing gold/weak labels.

The goal is high-recall candidate discovery, not automatic labeling.  The script
uses Europe PMC because it is keyless and returns abstracts/PMCIDs/DOIs.  It
prioritizes papers likely to contain RT-level or RT-variant-level prime-editing
activity / efficiency evidence, especially for RTs whose v3 predictions still
have ranking errors among active RTs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


RT_ALIASES: dict[str, list[str]] = {
    "MMLV-RT": ["MMLV", "M-MLV", "Moloney murine leukemia virus", "PE2", "PEmax"],
    "Tf1-RT": ["Tf1", "evoTf1", "rdTf1", "PE6b", "PE6c", "PE6d", "rPE20"],
    "Ty3-RT": ["Ty3"],
    "Er-RT": ["Er-RT", "Eubacterium rectale", "group II intron"],
    "Gs-RT": ["Gs-RT", "Geobacillus stearothermophilus", "group II intron"],
    "Ec48-RT": ["Ec48", "evoEc48", "rdEc48", "PE6a"],
    "Vp96-RT": ["Vp96"],
    "Rs-RT": ["Rs-RT", "retron Rs"],
    "Vc95-RT": ["Vc95"],
    "Ne144-RT": ["Ne144"],
    "KORV-RT": ["KORV", "koala retrovirus"],
    "WMSV-RT": ["WMSV", "woolly monkey sarcoma virus"],
    "BAEMV-RT": ["BAEMV", "baboon endogenous virus"],
    "PERV-RT": ["PERV", "porcine endogenous retrovirus"],
    "GALV-RT": ["GALV", "gibbon ape leukemia virus"],
    "AVIRE-RT": ["AVIRE", "avian retrovirus"],
    "MMTV-RT": ["MMTV", "mouse mammary tumor virus"],
    "MPMV-RT": ["MPMV", "Mason-Pfizer monkey virus"],
    "SRV2-RT": ["SRV2", "simian retrovirus 2"],
    "ASLV-RT": ["ASLV", "avian sarcoma leukosis virus"],
    "POL11ERV-RT": ["POL11ERV", "endogenous retrovirus"],
    "Marathon-RT": ["Marathon", "MarathonRT", "Marathon-RT"],
}

HIGH_VALUE_QUERIES: dict[str, str] = {
    "rt_level_pe_efficiency": '"prime editing" "reverse transcriptase" efficiency',
    "rt_variant_prime_editor": '"prime editor" "reverse transcriptase" variant efficiency',
    "alternative_rt_prime_editing": '"alternative reverse transcriptase" "prime editing"',
    "compact_efficient_prime_editors": '"compact" "efficient prime editors" "reverse transcriptase"',
    "phage_assisted_evolution_pe": '"phage-assisted evolution" "prime editors" "reverse transcriptase"',
    "PE6_family": 'PE6a PE6b PE6c PE6d "prime editing"',
    "Tf1_PE": 'Tf1 "prime editing" "reverse transcriptase"',
    "Ec48_PE": 'Ec48 "prime editing" "reverse transcriptase"',
    "Marathon_PE": 'Marathon "reverse transcriptase" "prime editing"',
    "untethered_RT_PE": '"untethered reverse transcriptase" "prime editing"',
    "split_PE_RT": '"Split-PE" "reverse transcriptase"',
    "retron_PE_RT": 'retron "reverse transcriptase" "prime editing"',
    "groupII_PE_RT": '"group II intron" "reverse transcriptase" "prime editing"',
    "PEmax_RT_engineering": 'PEmax "reverse transcriptase" engineering',
    "MMLV_RT_PE_mutation": '"M-MLV" "prime editor" "reverse transcriptase" mutation',
    "RT_screen_59": '"59" "reverse transcriptases" "prime editing"',
    "RT_screen_20": '"20" "reverse transcriptases" "detectable" "prime editing"',
    # Post-Doman / expanded-prior searches: these are not all RT-level gold,
    # but they capture papers that compare PE6/PE7/pvPE/rPE/UtPE editors and
    # therefore help build conservative external priors.
    "PERV_pvPE": 'PERV pvPE "prime editing" "reverse transcriptase"',
    "porcine_retrovirus_PE": '"porcine retrovirus" "prime editor" "reverse transcriptase"',
    "PE6c_rice": 'PE6c rice "prime editing" "reverse transcriptase"',
    "PE6c_tomato_UtPE": 'UtPE PE6c PE6ec tomato "prime editing"',
    "PE7_MMLV": 'PE7 PEmax "MMLV" "prime editing"',
    "MMLV_dNTP_PE": 'dNTP "Moloney murine leukemia virus reverse transcriptase" "prime editing"',
    "reverse_PE_erPEmax": 'erPEmax erPE7max "reverse transcriptase" "prime editing"',
    "EXPERT_prime_editing": 'EXPERT "prime editing" "PE2" "efficiency"',
    "zebrafish_PE6_PE7": 'zebrafish PE6b PE6c PE7 PEmax "prime editing"',
}

# Exact RT queries are useful for negative evidence too: a query that only finds
# old RT biology and no PE evidence tells us not to over-upweight that RT.
EXACT_RT_QUERY_TEMPLATE = '({aliases}) AND ("prime editing" OR "prime editor" OR PEmax OR PE2 OR PE6 OR "reverse transcriptase")'

GOLD_TERMS = [
    "efficiency",
    "editing frequencies",
    "editing efficiency",
    "fold improvement",
    "activity",
    "PE6",
    "rdTf1",
    "rdEc48",
    "evoTf1",
    "evoEc48",
    "Marathon",
    "MMLV-RTΔRH",
    "screen",
    "tested",
]
WEAK_ONLY_TERMS = ["delivery", "FEN1", "loop", "guide", "epegRNA", "DNA repair", "protocol", "review"]


def epmc_search(query: str, page_size: int = 40) -> list[dict]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {
            "query": query,
            "format": "json",
            "pageSize": page_size,
            "resultType": "core",
        }
    )
    req = urllib.request.Request(url, headers={"User-Agent": "OpenClaw literature curation"})
    with urllib.request.urlopen(req, timeout=45) as fh:
        payload = json.loads(fh.read().decode("utf-8"))
    return payload.get("resultList", {}).get("result", [])


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def match_terms(text: str, terms: Iterable[str]) -> list[str]:
    low = text.lower()
    return sorted({t for t in terms if t.lower() in low})


def matched_rts(text: str) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    for rt, aliases in RT_ALIASES.items():
        if any(alias.lower() in low for alias in aliases):
            hits.append(rt)
    return sorted(set(hits))


def classify_candidate(title: str, abstract: str, query_name: str, rts: list[str]) -> tuple[str, str]:
    text = f"{title} {abstract}"
    gold = match_terms(text, GOLD_TERMS)
    weak = match_terms(text, WEAK_ONLY_TERMS)
    low = text.lower()
    if "review" in low and not ("table" in low or "screen" in low):
        return "background_review", "review/background; check only if it cites primary RT tables"
    if rts and "prime" in low and ("efficien" in low or "activity" in low or "screen" in low or "PE6" in text):
        return "priority_gold_candidate", "RT/variant + prime-editing performance terms present"
    if "prime" in low and gold:
        return "manual_review", "prime-editing performance terms present but RT specificity unclear"
    if rts:
        return "rt_specific_prior_or_negative", "RT name matched but direct PE-efficiency language weak/absent"
    if weak:
        return "weak_or_method_candidate", "likely guide/delivery/architecture modifier rather than RT identity"
    return "background_review", "low RT-level signal"


def result_key(result: dict) -> tuple[str, str]:
    pmid = clean_text(result.get("pmid"))
    doi = clean_text(result.get("doi"))
    title = clean_text(result.get("title")).lower()
    return (pmid or doi or title, clean_text(result.get("source")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/curated/external_gold_literature_candidates_expanded.csv"))
    parser.add_argument("--page-size", type=int, default=35)
    parser.add_argument("--sleep", type=float, default=0.25)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    queries = dict(HIGH_VALUE_QUERIES)
    for rt, aliases in RT_ALIASES.items():
        alias_query = " OR ".join(f'"{a}"' for a in aliases)
        queries[f"exact_{rt}"] = EXACT_RT_QUERY_TEMPLATE.format(aliases=alias_query)

    by_key: dict[tuple[str, str], dict] = {}
    query_hits: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
    for query_name, query in queries.items():
        try:
            results = epmc_search(query, page_size=args.page_size)
        except Exception as exc:  # pragma: no cover - network dependent
            key = (f"ERROR:{query_name}", "ERROR")
            by_key[key] = {
                "query_names": query_name,
                "queries": query,
                "source": "ERROR",
                "id": "",
                "pmid": "",
                "pmcid": "",
                "doi": "",
                "title": f"SEARCH_ERROR: {exc}",
                "abstract": "",
                "journalTitle": "",
                "pubYear": "",
                "isOpenAccess": "",
                "hasSuppl": "",
                "matched_rts": "",
                "matched_gold_terms": "",
                "triage_label": "search_error",
                "triage_reason": str(exc),
                "curator_notes": "",
            }
            continue
        for result in results:
            key = result_key(result)
            title = clean_text(result.get("title"))
            abstract = clean_text(result.get("abstractText"))
            text = f"{title} {abstract}"
            rts = matched_rts(text + " " + query_name)
            gold_terms = match_terms(text, GOLD_TERMS)
            triage, reason = classify_candidate(title, abstract, query_name, rts)
            query_hits[key].append(query_name)
            if key not in by_key:
                by_key[key] = {
                    "query_names": "",
                    "queries": "",
                    "source": result.get("source", ""),
                    "id": result.get("id", ""),
                    "pmid": result.get("pmid", ""),
                    "pmcid": result.get("pmcid", ""),
                    "doi": result.get("doi", ""),
                    "title": title,
                    "abstract": abstract,
                    "journalTitle": result.get("journalTitle", ""),
                    "pubYear": result.get("pubYear", ""),
                    "isOpenAccess": result.get("isOpenAccess", ""),
                    "hasSuppl": result.get("hasSuppl", ""),
                    "matched_rts": ";".join(rts),
                    "matched_gold_terms": ";".join(gold_terms),
                    "triage_label": triage,
                    "triage_reason": reason,
                    "curator_notes": "",
                }
            else:
                # Keep strongest triage if later query found a more specific hit.
                priority = {
                    "search_error": -1,
                    "background_review": 0,
                    "weak_or_method_candidate": 1,
                    "rt_specific_prior_or_negative": 2,
                    "manual_review": 3,
                    "priority_gold_candidate": 4,
                }
                if priority.get(triage, 0) > priority.get(by_key[key]["triage_label"], 0):
                    by_key[key]["triage_label"] = triage
                    by_key[key]["triage_reason"] = reason
                merged_rts = sorted(set(filter(None, by_key[key]["matched_rts"].split(";"))) | set(rts))
                merged_terms = sorted(set(filter(None, by_key[key]["matched_gold_terms"].split(";"))) | set(gold_terms))
                by_key[key]["matched_rts"] = ";".join(merged_rts)
                by_key[key]["matched_gold_terms"] = ";".join(merged_terms)
        time.sleep(args.sleep)

    rows = []
    for key, row in by_key.items():
        row = dict(row)
        row["query_names"] = ";".join(sorted(set(query_hits.get(key, [])))) or row.get("query_names", "")
        rows.append(row)

    sort_order = {
        "priority_gold_candidate": 0,
        "manual_review": 1,
        "rt_specific_prior_or_negative": 2,
        "weak_or_method_candidate": 3,
        "background_review": 4,
        "search_error": 9,
    }
    rows.sort(key=lambda r: (sort_order.get(r["triage_label"], 8), -len(r.get("matched_rts", "")), str(r.get("pubYear", ""))))

    fieldnames = [
        "query_names",
        "queries",
        "source",
        "id",
        "pmid",
        "pmcid",
        "doi",
        "title",
        "abstract",
        "journalTitle",
        "pubYear",
        "isOpenAccess",
        "hasSuppl",
        "matched_rts",
        "matched_gold_terms",
        "triage_label",
        "triage_reason",
        "curator_notes",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    counts = pd.Series([r["triage_label"] for r in rows]).value_counts().to_dict()
    print(f"saved {len(rows)} unique expanded candidates -> {args.output}")
    print(counts)
    print("top priority candidates:")
    for row in rows[:20]:
        print(f"- {row['triage_label']} | PMID {row['pmid']} | {row['matched_rts']} | {row['title'][:120]}")


if __name__ == "__main__":
    main()
