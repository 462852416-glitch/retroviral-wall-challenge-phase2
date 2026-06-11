#!/usr/bin/env python3
"""Build ESM2-based RT sequence graph and Doman-seeded label propagation."""
from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import shutil

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMB = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"
DEFAULT_MANIFEST = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.manifest.csv"
DEFAULT_OUT = ROOT / "outputs" / "bigset_esm2_label_propagation_balanced"
DEFAULT_PKG = ROOT / "submission_draft_bigset_esm2_label_propagation_balanced"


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


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def build_knn_graph(X: np.ndarray, k: int, temperature: float) -> sparse.csr_matrix:
    Xn = l2_normalize(X.astype(np.float32))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(Xn)
    dist, idx = nn.kneighbors(Xn, return_distance=True)
    rows, cols, vals = [], [], []
    for i in range(idx.shape[0]):
        for d, j in zip(dist[i, 1:], idx[i, 1:]):
            sim = max(0.0, 1.0 - float(d))
            if sim <= 0:
                continue
            rows.append(i); cols.append(int(j)); vals.append(sim ** temperature)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(X.shape[0], X.shape[0]))
    W = W.maximum(W.T)
    return row_normalize(W)


def propagate(W: sparse.csr_matrix, seed: np.ndarray, seed_mask: np.ndarray, alpha: float, iters: int) -> np.ndarray:
    y0 = np.zeros_like(seed, dtype=float)
    y0[seed_mask] = seed[seed_mask]
    y = y0.copy()
    for _ in range(iters):
        y = alpha * W.dot(y) + (1 - alpha) * y0
        y[seed_mask] = seed[seed_mask]
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--package-dir", type=Path, default=DEFAULT_PKG)
    ap.add_argument("--neighbors", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--iters", type=int, default=80)
    args = ap.parse_args()
    out = args.output_dir; pkg = args.package_dir
    out.mkdir(parents=True, exist_ok=True); pkg.mkdir(parents=True, exist_ok=True)

    z = np.load(args.embeddings, allow_pickle=True)
    X = z["embeddings"].astype(np.float32)
    node_ids = z["node_ids"].astype(str)
    manifest = pd.read_csv(args.manifest)
    if len(manifest) != len(node_ids):
        raise ValueError(f"manifest rows {len(manifest)} != embeddings {len(node_ids)}")
    manifest["node_id"] = node_ids

    chal_nodes = [f"challenge::{x}" for x in pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")["rt_name"]]
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    challenge_idx = np.array([id_to_idx[n] for n in chal_nodes], dtype=int)

    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    best = pd.read_csv(ROOT / "submission_draft_external_prior_v4_positive_tieonly" / "kaggle_submission.csv")
    doman = pd.read_csv(ROOT / "data" / "curated" / "external_prior_seed_v4.csv")
    chal = raw[["rt_name", "rt_family", "active", "pe_efficiency_pct"]].copy()
    chal = chal.merge(best.rename(columns={"predicted_score": "score_current_best"}), on="rt_name", how="left")
    chal = chal.merge(doman[["rt_name", "external_prior_score"]], on="rt_name", how="left")
    chal = chal.merge(manifest.iloc[challenge_idx][["node_id", "full_length", "crop_start", "crop_end", "motif"]].assign(rt_name=chal["rt_name"].to_numpy()), on="rt_name", how="left")

    W = build_knn_graph(X, args.neighbors, args.temperature)
    seed = np.zeros(len(node_ids), dtype=float)
    seed_mask = np.zeros(len(node_ids), dtype=bool)
    seed_scores = norm01(chal["external_prior_score"].to_numpy(float))
    seed[challenge_idx] = seed_scores
    seed_mask[challenge_idx] = True

    # Leave-one-challenge-out propagation gives a non-trivial graph score for seed nodes.
    loo_scores = []
    for local_i, global_i in enumerate(challenge_idx):
        mask = seed_mask.copy()
        mask[global_i] = False
        yy = propagate(W, seed, mask, args.alpha, args.iters)
        loo_scores.append(float(yy[global_i]))
    chal["esm2_labelprop_loo_score"] = loo_scores
    esm_norm = norm01(chal["esm2_labelprop_loo_score"].to_numpy(float))

    # nearest ESM2 neighbors for interpretability
    Xn = l2_normalize(X)
    nn = NearestNeighbors(n_neighbors=8, metric="cosine", algorithm="brute", n_jobs=-1).fit(Xn)
    dist, idx = nn.kneighbors(Xn[challenge_idx], return_distance=True)
    nearest = []
    for row_dist, row_idx in zip(dist, idx):
        parts = []
        for d, j in zip(row_dist[1:], row_idx[1:]):
            m = manifest.iloc[int(j)]
            parts.append(f"{m['node_id']}:{m.get('family','')}:{1-float(d):.3f}")
        nearest.append("; ".join(parts[:5]))
    chal["nearest_esm2_neighbors"] = nearest

    base = chal["score_current_best"].to_numpy(float)
    y = chal["active"].astype(int).to_numpy()
    eff = chal["pe_efficiency_pct"].fillna(0).to_numpy(float)

    candidates: dict[str, tuple[np.ndarray, str]] = {}
    candidates["current_best"] = (base.copy(), "Existing best Doman ordinal + positive tie-only tweak.")
    for eps in [0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]:
        tag = f"{eps:g}".replace(".", "p")
        candidates[f"esm2_labelprop_all_eps{tag}"] = (
            (1 - eps) * base + eps * esm_norm,
            f"Blend current best with ESM2 RT-core bigset label-propagation score eps={eps:g}.",
        )
    low_pos = chal["external_prior_score"].between(0.41, 0.55).to_numpy(bool)
    centered = esm_norm - float(np.mean(esm_norm[low_pos]))
    for eps in [0.0005, 0.001, 0.005, 0.01, 0.02, 0.05]:
        tag = f"{eps:g}".replace(".", "p")
        pred = base.copy()
        pred[low_pos] = pred[low_pos] + eps * centered[low_pos]
        candidates[f"esm2_labelprop_lowpos_eps{tag}"] = (
            pred,
            f"Use ESM2 label-propagation only to tiebreak low-positive Doman RTs eps={eps:g}.",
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
    chal.to_csv(out / "esm2_labelprop_features_for_challenge.csv", index=False)

    for p in pkg.glob("*"):
        if p.is_file(): p.unlink()
    for name in summary["submission"].head(8):
        shutil.copy2(out / f"kaggle_submission_{name}.csv", pkg / f"kaggle_submission_{name}.csv")
    summary.to_csv(pkg / "selected_submission_metrics.csv", index=False)
    (pkg / "README_SUBMISSION.md").write_text(summary.to_markdown(index=False) + "\n", encoding="utf-8")

    report = ["# ESM2 bigset label-propagation v1\n\n"]
    report.append(f"Embeddings: `{args.embeddings}` shape={X.shape}; k={args.neighbors}; alpha={args.alpha}; iters={args.iters}.\n\n")
    report.append("## Metrics\n\n")
    report.append(summary.to_markdown(index=False))
    report.append("\n\n## Challenge ESM2 graph scores\n\n")
    report.append(chal[["rt_name", "rt_family", "external_prior_score", "score_current_best", "esm2_labelprop_loo_score", "active", "pe_efficiency_pct", "motif", "crop_start", "crop_end", "nearest_esm2_neighbors"]].to_markdown(index=False))
    (out / "report.md").write_text("".join(report), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"report -> {out / 'report.md'}")


if __name__ == "__main__":
    main()
