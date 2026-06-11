#!/usr/bin/env python3
"""Build large-RT-set similarity priors for the 57 challenge RTs.

The large UniProt RT set is label-free, so this script does not pretend it can
create new PE labels.  Instead it uses the big set to fit a sequence-space
TF-IDF representation, then asks whether sequence-neighborhood evidence around
Doman-positive / Doman-negative challenge RTs improves the current Doman prior.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.metrics.pairwise import cosine_similarity

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIG = ROOT / "data" / "external" / "rt_bigset" / "uniprot_rt_bigset.csv"
DEFAULT_OUT = ROOT / "outputs" / "bigset_similarity_prior"
DEFAULT_PKG = ROOT / "submission_draft_bigset_similarity_prior"


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def score(y: np.ndarray, eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def topk_mean(arr: np.ndarray, k: int = 5) -> float:
    if arr.size == 0:
        return 0.0
    vals = np.sort(arr)[-min(k, arr.size) :]
    return float(vals.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bigset", type=Path, default=DEFAULT_BIG)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--package-dir", type=Path, default=DEFAULT_PKG)
    args = ap.parse_args()
    out_dir = args.output_dir
    pkg_dir = args.package_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    if not args.bigset.exists():
        raise FileNotFoundError(f"Missing {args.bigset}. Run collection first.")

    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    big = pd.read_csv(args.bigset)
    best = pd.read_csv(ROOT / "submission_draft_external_prior_v4_positive_tieonly" / "kaggle_submission.csv")
    doman = pd.read_csv(ROOT / "data" / "curated" / "doman_2023_table_s1_rt_screen_evidence.csv")
    prior = pd.read_csv(ROOT / "data" / "curated" / "external_prior_seed_v4.csv")

    df = raw[["rt_name", "rt_family", "sequence", "active", "pe_efficiency_pct"]].copy()
    df = df.merge(best.rename(columns={"predicted_score": "score_current_best"}), on="rt_name", how="left")
    df = df.merge(doman[["rt_name", "doman_detectable_pe_activity"]], on="rt_name", how="left")
    df = df.merge(prior[["rt_name", "external_prior_score"]], on="rt_name", how="left")
    df["doman_detectable_pe_activity"] = df["doman_detectable_pe_activity"].fillna(False).astype(bool)

    # Fit sequence representation on large unlabeled RT universe + challenge sequences.
    corpus = pd.concat(
        [
            df[["rt_name", "sequence"]].assign(source="challenge"),
            big[["uniprot_accession", "sequence"]].rename(columns={"uniprot_accession": "rt_name"}).assign(source="uniprot_bigset"),
        ],
        ignore_index=True,
    )
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=50000, lowercase=False, dtype=np.float32)
    X = vectorizer.fit_transform(corpus["sequence"].astype(str).tolist())
    X_chal = X[: len(df)]
    X_big = X[len(df) :]

    # Challenge-to-challenge similarity: Doman positives/negatives as PE-specific seed labels.
    sim_cc = cosine_similarity(X_chal, X_chal)
    y_doman = df["doman_detectable_pe_activity"].to_numpy(bool)
    pos_nei, neg_nei, signed_nei = [], [], []
    nearest_pos_name, nearest_neg_name = [], []
    for i in range(len(df)):
        pos_idx = np.where(y_doman)[0]
        neg_idx = np.where(~y_doman)[0]
        pos_idx = pos_idx[pos_idx != i]
        neg_idx = neg_idx[neg_idx != i]
        ps = sim_cc[i, pos_idx] if len(pos_idx) else np.array([])
        ns = sim_cc[i, neg_idx] if len(neg_idx) else np.array([])
        pos_nei.append(topk_mean(ps, 5))
        neg_nei.append(topk_mean(ns, 5))
        signed_nei.append(pos_nei[-1] - neg_nei[-1])
        nearest_pos_name.append(df.iloc[pos_idx[int(np.argmax(ps))]]["rt_name"] if len(ps) else "")
        nearest_neg_name.append(df.iloc[neg_idx[int(np.argmax(ns))]]["rt_name"] if len(ns) else "")

    df["seq_pos_neighbor_sim"] = pos_nei
    df["seq_neg_neighbor_sim"] = neg_nei
    df["seq_signed_doman_neighbor_score"] = signed_nei
    df["nearest_doman_positive_rt"] = nearest_pos_name
    df["nearest_doman_negative_rt"] = nearest_neg_name

    # Challenge-to-bigset nearest neighbors: helps interpret family/annotation support.
    sim_cb = cosine_similarity(X_chal, X_big)
    top_big_idx = np.argmax(sim_cb, axis=1)
    df["nearest_bigset_similarity"] = sim_cb[np.arange(len(df)), top_big_idx]
    df["nearest_bigset_accession"] = big.iloc[top_big_idx]["uniprot_accession"].to_numpy()
    df["nearest_bigset_name"] = big.iloc[top_big_idx]["protein_names"].to_numpy()
    df["nearest_bigset_family"] = big.iloc[top_big_idx]["inferred_rt_family"].to_numpy()
    df["nearest_bigset_reviewed"] = big.iloc[top_big_idx]["reviewed"].to_numpy()

    # Candidate variants: keep current Doman prior as scaffold, test sequence/bigset tiebreaks.
    y = df["active"].astype(int).to_numpy()
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(float)
    base = df["score_current_best"].to_numpy(float)
    signed = norm01(df["seq_signed_doman_neighbor_score"].to_numpy(float))
    bigsim = norm01(df["nearest_bigset_similarity"].to_numpy(float))
    combined = norm01(0.75 * signed + 0.25 * bigsim)

    candidates: dict[str, tuple[np.ndarray, str]] = {}
    candidates["current_best"] = (base.copy(), "Existing best Doman ordinal + low-positive tie-only tweak.")

    # Tiny all-score blend. This generally should not cross Doman gaps unless eps is large.
    for eps in [0.0001, 0.001, 0.005, 0.01, 0.02, 0.05]:
        candidates[f"all_seqbig_eps{eps:g}".replace(".", "p")] = (
            (1 - eps) * base + eps * combined,
            f"Current best blended with sequence-neighborhood+bigset similarity at eps={eps:g}.",
        )

    # Low-positive only sequence-neighborhood tiebreak.
    low_pos = df["doman_detectable_pe_activity"].to_numpy(bool) & df["external_prior_score"].between(0.41, 0.55).to_numpy(bool)
    centered = combined - float(np.mean(combined[low_pos]))
    for eps in [0.001, 0.005, 0.01, 0.02, 0.05, 0.08]:
        pred = base.copy()
        pred[low_pos] = pred[low_pos] + eps * centered[low_pos]
        candidates[f"lowpos_seqbig_eps{eps:g}".replace(".", "p")] = (
            pred,
            f"Current best plus eps={eps:g} sequence/bigset tiebreak within low-positive Doman RTs.",
        )

    # Inactive-only sequence-neighborhood tiebreak.
    inactive = ~df["doman_detectable_pe_activity"].to_numpy(bool)
    centered_i = combined - float(np.mean(combined[inactive]))
    for eps in [0.0001, 0.001, 0.005, 0.01]:
        pred = base.copy()
        pred[inactive] = pred[inactive] + eps * centered_i[inactive]
        candidates[f"inactive_seqbig_eps{eps:g}".replace(".", "p")] = (
            pred,
            f"Current best plus eps={eps:g} sequence/bigset tiebreak among Doman-negative RTs.",
        )

    rows = []
    for name, (pred, desc) in candidates.items():
        metrics = score(y, eff, pred)
        rows.append({"submission": name, "description": desc, **metrics})
        out = df.copy()
        out["predicted_score"] = pred
        out.to_csv(out_dir / f"predictions_{name}.csv", index=False)
        out[["rt_name", "predicted_score"]].to_csv(out_dir / f"kaggle_submission_{name}.csv", index=False)

    summary = pd.DataFrame(rows).sort_values("cls", ascending=False)
    summary.to_csv(out_dir / "selected_submission_metrics.csv", index=False)
    (out_dir / "selected_submission_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    df.to_csv(out_dir / "bigset_similarity_features_for_challenge.csv", index=False)

    for p in pkg_dir.glob("*"):
        if p.is_file():
            p.unlink()
    # Package locally best non-identical-looking candidates for later probing.
    for name in summary["submission"].head(6):
        src = out_dir / f"kaggle_submission_{name}.csv"
        if src.exists():
            import shutil
            shutil.copy2(src, pkg_dir / f"kaggle_submission_{name}.csv")
    summary.to_csv(pkg_dir / "selected_submission_metrics.csv", index=False)
    (pkg_dir / "README_SUBMISSION.md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")

    report = ["# Big RT set similarity prior v1\n\n"]
    report.append(f"UniProt RT bigset rows: {len(big)}. Challenge RTs: {len(df)}. TF-IDF features: {len(vectorizer.vocabulary_)}.\n\n")
    report.append("## Local metrics\n\n")
    report.append(summary.to_markdown(index=False))
    report.append("\n\n## Nearest bigset / Doman neighbor features\n\n")
    show = df[["rt_name", "rt_family", "external_prior_score", "seq_signed_doman_neighbor_score", "nearest_doman_positive_rt", "nearest_doman_negative_rt", "nearest_bigset_similarity", "nearest_bigset_accession", "nearest_bigset_family", "nearest_bigset_name"]]
    report.append(show.to_markdown(index=False))
    (out_dir / "report.md").write_text("".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"features -> {out_dir / 'bigset_similarity_features_for_challenge.csv'}")
    print(f"report -> {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
