#!/usr/bin/env python3
"""Embed challenge RTs + UniProt RT bigset with ESM2.

Designed to run with the system Python on this Mac, because the project venv may
not have torch/esm installed.  It avoids pandas so the output can be consumed by
project scripts later.

For long/fusion proteins, the default representation is RT-core-ish rather than
blind full-length: crop to a window around the YXDD-like catalytic motif when
found, otherwise use a centered/head crop.  This reduces contamination from Gag,
Cas1, endonuclease, RNaseH, etc.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
import esm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIG = ROOT / "data" / "external" / "rt_bigset_balanced" / "uniprot_rt_bigset_balanced.csv"
DEFAULT_CHALLENGE = ROOT / "data" / "raw" / "rt_sequences.csv"
DEFAULT_OUT = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"

YXDD_RE = re.compile(r"[YF][A-Z]DD")
VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def clean_seq(seq: str) -> str:
    seq = (seq or "").strip().upper().replace(" ", "").replace("*", "")
    return "".join(ch if ch in VALID_AA else "X" for ch in seq)


def rt_core_crop(seq: str, max_len: int = 1000) -> tuple[str, str, int, int]:
    seq = clean_seq(seq)
    n = len(seq)
    if n <= max_len:
        motif = YXDD_RE.search(seq)
        return seq, (motif.group(0) if motif else ""), 0, n
    motif = YXDD_RE.search(seq)
    if motif:
        center = (motif.start() + motif.end()) // 2
        start = max(0, min(n - max_len, center - max_len // 2))
        end = start + max_len
        return seq[start:end], motif.group(0), start, end
    # No catalytic motif found: keep a central crop for fusion proteins.  For
    # very long LINE/telomerase proteins this is imperfect, but better than
    # hard-failing.  Later we can replace this with HMMER/Pfam domain bounds.
    start = max(0, (n - max_len) // 2)
    end = start + max_len
    return seq[start:end], "", start, end


def load_records(bigset: Path, challenge: Path, max_big: int | None = None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for r in read_csv_rows(challenge):
        seq, motif, start, end = rt_core_crop(r.get("sequence", ""))
        out.append({
            "node_id": f"challenge::{r['rt_name']}",
            "source": "challenge",
            "name": r["rt_name"],
            "family": r.get("rt_family", ""),
            "full_length": str(len(clean_seq(r.get("sequence", "")))),
            "crop_start": str(start),
            "crop_end": str(end),
            "motif": motif,
            "sequence": seq,
        })
    big_rows = read_csv_rows(bigset)
    if max_big is not None:
        big_rows = big_rows[:max_big]
    for r in big_rows:
        seq, motif, start, end = rt_core_crop(r.get("sequence", ""))
        acc = r.get("uniprot_accession", "") or r.get("Entry", "")
        out.append({
            "node_id": f"uniprot::{acc}",
            "source": "uniprot_bigset",
            "name": acc,
            "family": r.get("inferred_rt_family", ""),
            "full_length": str(len(clean_seq(r.get("sequence", "")))),
            "crop_start": str(start),
            "crop_end": str(end),
            "motif": motif,
            "sequence": seq,
        })
    # exact-dedup by node_id, then sequence hash is kept only as metadata (do not
    # remove challenge rows even if sequence duplicates a UniProt record).
    for r in out:
        r["seq_hash"] = hashlib.sha256(r["sequence"].encode()).hexdigest()[:20]
    return out


def device_name(prefer: str) -> str:
    if prefer == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return prefer


def write_manifest(records: list[dict[str, str]], path: Path) -> None:
    fields = ["node_id", "source", "name", "family", "full_length", "crop_start", "crop_end", "motif", "seq_hash"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in fields})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bigset", type=Path, default=DEFAULT_BIG)
    ap.add_argument("--challenge", type=Path, default=DEFAULT_CHALLENGE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--max-big", type=int, default=None, help="debug/subset mode")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.manifest or args.out.with_suffix(".manifest.csv")

    records = load_records(args.bigset, args.challenge, args.max_big)
    dev = device_name(args.device)
    print(f"records={len(records)} device={dev} out={args.out}")

    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model = model.eval().to(dev)
    batch_converter = alphabet.get_batch_converter()

    embeddings = []
    node_ids = []
    with torch.no_grad():
        for start in range(0, len(records), args.batch_size):
            batch = records[start : start + args.batch_size]
            labels = [r["node_id"] for r in batch]
            seqs = [r["sequence"] for r in batch]
            _, _, toks = batch_converter(list(zip(labels, seqs)))
            toks = toks.to(dev)
            out = model(toks, repr_layers=[6], return_contacts=False)
            reps = out["representations"][6]
            for i, seq in enumerate(seqs):
                # tokens: BOS, residues, EOS. Pool residues only.
                emb = reps[i, 1 : len(seq) + 1].mean(dim=0).detach().cpu().numpy().astype(np.float32)
                embeddings.append(emb)
                node_ids.append(labels[i])
            if (start // args.batch_size + 1) % 20 == 0 or start + args.batch_size >= len(records):
                print(f"embedded {min(start + args.batch_size, len(records))}/{len(records)}")

    emb_arr = np.vstack(embeddings).astype(np.float32)
    np.savez_compressed(args.out, embeddings=emb_arr, node_ids=np.array(node_ids, dtype=object))
    write_manifest(records, manifest)
    print(f"saved embeddings {emb_arr.shape} -> {args.out}")
    print(f"saved manifest -> {manifest}")


if __name__ == "__main__":
    main()
