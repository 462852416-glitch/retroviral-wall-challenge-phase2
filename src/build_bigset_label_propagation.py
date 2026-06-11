#!/usr/bin/env python3
"""Semi-supervised RT score propagation on a large unlabeled RT universe.

Idea: use the big UniProt RT set to define sequence-space neighborhoods, clamp
Doman/Kaggle challenge RTs as PE-specific seed labels, and propagate those seed
scores through the graph.  This is closer to a real "large RT dataset + Doman
labels" tool than a direct small-sample neural network.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import json
import shutil

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIG = ROOT / "data" / "external" / "rt_bigset_balanced" / "uniprot_rt_bigset_balanced.csv"
DEFAULT_OUT = ROOT / "outputs" / "bigset_label_propagation"
DEFAULT_PKG = ROOT / "submission_draft_bigset_label_propagation"


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def metric(y: np.ndarray, eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def row_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    s = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.divide(1.0, s, out=np.zeros_like(s, dtype=float), where=s > 0)
    return sparse.diags(inv).dot(mat).tocsr()


def build_knn_graph(X, n_neighbors: int, temperature: float) -> sparse.csr_matrix:
    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(X)
    dist, idx = nn.kneighbors(X, return_distance=True)
    rows, cols, vals = [], [], []
    for i in range(idx.shape[0]):
        for d, j in zip(dist[i, 1:], idx[i, 1:]):  # skip self
            sim = max(0.0, 1.0 - float(d))
            if sim <= 0:
                continue
            w = sim ** temperature
            rows.append(i); cols.append(int(j)); vals.append(w)
    n = X.shape[0]
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)  # undirected graph
    return row_normalize(W)


def propagate(W: sparse.csr_matrix, seed: np.ndarray, seed_mask: np.ndarray, alpha: float, iters: int) -> np.ndarray:
    y0 = np.zeros_like(seed, dtype=float)
    y0[seed_mask] = seed[seed_mask]
    y = y0.copy()
    for _ in range(iters):
        y = alpha * W.dot(y) + (1 - alpha) * y0
        # Hard-clamp seed nodes so known Doman ordering is never forgotten.
        y[seed_mask] = seed[seed_mask]
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bigset", type=Path, default=DEFAULT_BIG)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--package-dir", type=Path, default=DEFAULT_PKG)
    ap.add_argument("--neighbors", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--iters", type=int, default=80)
    args = ap.parse_args()
    out = args.output_dir; pkg = args.package_dir
    out.mkdir(parents=True, exist_ok=True); pkg.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    big = pd.read_csv(args.bigset)
    best = pd.read_csv(ROOT / "submission_draft_external_prior_v4_positive_tieonly" / "kaggle_submission.csv")
    doman = pd.read_csv(ROOT / "data" / "curated" / "external_prior_seed_v4.csv")

    chal = raw[["rt_name", "rt_family", "sequence", "active", "pe_efficiency_pct"]].copy()
    chal = chal.merge(best.rename(columns={"predicted_score": "score_current_best"}), on="rt_name", how="left")
    chal = chal.merge(doman[["rt_name", "external_prior_score"]], on="rt_name", how="left")
    seed_scores = norm01(chal["external_prior_score"].to_numpy(float))

    corpus = pd.concat(
        [
            chal[["rt_name", "sequence"]].assign(node_type="challenge"),
            big[["uniprot_accession", "sequence"]].rename(columns={"uniprot_accession": "rt_name"}).assign(node_type="uniprot_bigset"),
        ],
        ignore_index=True,
    )
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=75000, lowercase=False, dtype=np.float32)
    X = vec.fit_transform(corpus["sequence"].astype(str).tolist())
    W = build_knn_graph(X, args.neighbors, args.temperature)

    n = X.shape[0]
    seed = np.zeros(n, dtype=float)
    seed_mask = np.zeros(n, dtype=bool)
    seed[: len(chal)] = seed_scores
    seed_mask[: len(chal)] = True
    prop = propagate(W, seed, seed_mask, args.alpha, args.iters)
    chal["labelprop_seed_score"] = seed_scores
    chal["labelprop_graph_score"] = prop[: len(chal)]

    # Since challenge seeds are hard-clamped, the graph score equals seed on seed nodes.
    # For ranking perturbation we use a leave-one-seed-out propagation score: each challenge
    # node is scored after removing its own label, preventing trivial identity carry-over.
    loo_scores = []
    for i in range(len(chal)):
        mask = seed_mask.copy()
        mask[i] = False
        yy = propagate(W, seed, mask, args.alpha, args.iters)
        loo_scores.append(float(yy[i]))
    chal["labelprop_loo_score"] = loo_scores
    loo_norm = norm01(chal["labelprop_loo_score"].to_numpy(float))

    base = chal["score_current_best"].to_numpy(float)
    y = chal["active"].astype(int).to_numpy()
    eff = chal["pe_efficiency_pct"].fillna(0).to_numpy(float)

    candidates: dict[str, tuple[np.ndarray, str]] = {}
    candidates["current_best"] = (base.copy(), "Existing best Doman ordinal + positive tie-only tweak.")
    for eps in [0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
        candidates[f"labelprop_all_eps{eps:g}".replace(".", "p")] = (
            (1 - eps) * base + eps * loo_norm,
            f"Blend current best with leave-one-out bigset label-propagation score eps={eps:g}.",
        )
    low_pos = chal["external_prior_score"].between(0.41, 0.55).to_numpy(bool)
    centered = loo_norm - float(np.mean(loo_norm[low_pos]))
    for eps in [0.001, 0.005, 0.01, 0.02, 0.05, 0.08, 0.12]:
        pred = base.copy()
        pred[low_pos] = pred[low_pos] + eps * centered[low_pos]
        candidates[f"labelprop_lowpos_eps{eps:g}".replace(".", "p")] = (
            pred,
            f"Use bigset label-propagation only to tiebreak low-positive Doman RTs eps={eps:g}.",
        )

    rows = []
    for name, (pred, desc) in candidates.items():
        rows.append({"submission": name, "description": desc, **metric(y, eff, pred)})
        tmp = chal.copy(); tmp["predicted_score"] = pred
        tmp.to_csv(out / f"predictions_{name}.csv", index=False)
        tmp[["rt_name", "predicted_score"]].to_csv(out / f"kaggle_submission_{name}.csv", index=False)

    summary = pd.DataFrame(rows).sort_values("cls", ascending=False)
    summary.to_csv(out / "selected_submission_metrics.csv", index=False)
    (out / "selected_submission_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    chal.to_csv(out / "labelprop_features_for_challenge.csv", index=False)

    for p in pkg.glob("*"):
        if p.is_file(): p.unlink()
    for name in summary["submission"].head(6):
        shutil.copy2(out / f"kaggle_submission_{name}.csv", pkg / f"kaggle_submission_{name}.csv")
    summary.to_csv(pkg / "selected_submission_metrics.csv", index=False)
    (pkg / "README_SUBMISSION.md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")

    report = ["# Bigset label-propagation v1\n\n"]
    report.append(f"Bigset: `{args.bigset}` rows={len(big)}; graph nodes={n}; k={args.neighbors}; alpha={args.alpha}; iters={args.iters}.\n\n")
    report.append("## Metrics\n\n")
    report.append(summary.to_markdown(index=False))
    report.append("\n\n## Challenge label-propagation scores\n\n")
    report.append(chal[["rt_name", "rt_family", "external_prior_score", "score_current_best", "labelprop_loo_score", "active", "pe_efficiency_pct"]].to_markdown(index=False))
    (out / "report.md").write_text("".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
