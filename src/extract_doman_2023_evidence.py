#!/usr/bin/env python3
"""Extract Doman 2023 RT-screen evidence from the open-access supplement.

Source: Doman et al. 2023, Cell, PMID 37657419 / PMCID PMC10482982,
Table S1 (`mmc2.xlsx`).  The spreadsheet note says: "Enzymes highlighted in
green show activity in the prime editing system as shown in Figure 1C."  We use
that formatting as a direct RT-level detectable-prime-editing screen label.

This script intentionally does not read challenge labels/predictions.  It only
parses the external paper supplement and joins RT names to the local 57-RT table
for bookkeeping.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


DEFAULT_SUPPLEMENT = Path("data/external/doman_2023/oa_package/PMC10482982/mmc2.xlsx")
DEFAULT_RAW_RTS = Path("data/raw/rt_sequences.csv")
DEFAULT_OUTPUT = Path("data/curated/doman_2023_table_s1_rt_screen_evidence.csv")
DEFAULT_REPORT = Path("outputs/doman_2023_evidence/table_s1_screen_evidence.md")


def normalize_rt_name(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    text = text.lstrip(">").strip()
    # Sequence cells often include only the name after ">"; keep the first token.
    text = text.split()[0] if text else ""
    return text


def extract_screen_rows(supplement: Path) -> pd.DataFrame:
    wb = load_workbook(supplement, data_only=False)
    ws = wb["Table S1"]
    rows: list[dict] = []
    for row_idx in range(1, ws.max_row + 1):
        cell_a = ws.cell(row_idx, 1).value
        cell_b = ws.cell(row_idx, 2)
        name = normalize_rt_name(cell_b.value)
        # The first screen is numbered 1..57 in column A; rows after that are
        # additional BLAST/phylogeny sequences and not part of Figure 1C.
        if not isinstance(cell_a, int) or cell_a < 1 or cell_a > 57 or not name:
            continue
        fill_type = cell_b.fill.fill_type
        rows.append(
            {
                "doman_screen_index": int(cell_a),
                "rt_name": name,
                "doman_detectable_pe_activity": bool(fill_type == "solid"),
                "doman_evidence_tier": "direct_detectable_PE_activity" if fill_type == "solid" else "direct_screened_no_detectable_activity",
                "source_pmid": "37657419",
                "source_pmcid": "PMC10482982",
                "source_doi": "10.1016/j.cell.2023.07.039",
                "source_table": "Doman 2023 Table S1 / Figure 1C",
                "source_note": "Table S1 note: enzymes highlighted in green show activity in the prime editing system as shown in Figure 1C.",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement", type=Path, default=DEFAULT_SUPPLEMENT)
    parser.add_argument("--raw-rts", type=Path, default=DEFAULT_RAW_RTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    evidence = extract_screen_rows(args.supplement)
    raw = pd.read_csv(args.raw_rts)[["rt_name", "rt_family"]]
    out = raw.merge(evidence, on="rt_name", how="left", validate="one_to_one")
    out["matched_doman_table_s1"] = out["doman_screen_index"].notna()
    out.to_csv(args.output, index=False)

    positives = out[out["doman_detectable_pe_activity"] == True].sort_values("doman_screen_index")  # noqa: E712
    negatives = out[out["doman_detectable_pe_activity"] == False].sort_values("doman_screen_index")  # noqa: E712
    missing = out[out["matched_doman_table_s1"] == False].sort_values("rt_name")  # noqa: E712

    report: list[str] = []
    report.append("# Doman 2023 Table S1 RT-screen evidence\n\n")
    report.append("Source: Doman et al. Cell 2023, PMID 37657419 / PMCID PMC10482982 / DOI 10.1016/j.cell.2023.07.039.\n\n")
    report.append("Evidence rule: Table S1 explicitly states that enzymes highlighted in green show activity in the prime editing system as shown in Figure 1C. The script parses that spreadsheet formatting; no challenge truth columns are used.\n\n")
    report.append(f"- Matched challenge RTs: {int(out['matched_doman_table_s1'].sum())}/{len(out)}\n")
    report.append(f"- Direct detectable PE activity positives: {len(positives)}\n")
    report.append(f"- Direct screened no-detectable-activity negatives: {len(negatives)}\n")
    report.append(f"- Missing from parsed Table S1 screen rows: {len(missing)}\n\n")
    report.append("## Direct positives\n\n")
    report.append("| screen index | RT | family | evidence |\n|---:|---|---|---|\n")
    for _, row in positives.iterrows():
        report.append(f"| {int(row['doman_screen_index'])} | {row['rt_name']} | {row['rt_family']} | {row['doman_evidence_tier']} |\n")
    report.append("\n## Direct screened negatives\n\n")
    report.append("| screen index | RT | family | evidence |\n|---:|---|---|---|\n")
    for _, row in negatives.iterrows():
        report.append(f"| {int(row['doman_screen_index'])} | {row['rt_name']} | {row['rt_family']} | {row['doman_evidence_tier']} |\n")
    if not missing.empty:
        report.append("\n## Unmatched local RT names\n\n")
        for name in missing["rt_name"]:
            report.append(f"- {name}\n")
    args.report.write_text("".join(report), encoding="utf-8")

    print(f"saved evidence -> {args.output}")
    print(f"saved report -> {args.report}")
    print(f"positives={len(positives)} negatives={len(negatives)} matched={int(out['matched_doman_table_s1'].sum())}/{len(out)}")


if __name__ == "__main__":
    main()
