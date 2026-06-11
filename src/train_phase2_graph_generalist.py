#!/usr/bin/env python3
"""Phase-2 graph generalist: ESM2 bigset graph + train-label propagation.

This is a Phase-2-compatible variant: during LOFO, held-out family labels are
hidden; only training-fold public RT labels are used as seeds.  The 5894 UniProt
RTs are unlabeled bridge nodes.  For final Phase 2, all 57 public RT labels would
be clamped, then unseen candidate RT embeddings are inserted/scored by the same
propagation / neighbor-transfer logic.

No Doman lookup or external PE table is used as the target signal here.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMB = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"
DEFAULT_MANIFEST = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.manifest.csv"
DEFAULT_OUT = ROOT / "outputs" / "phase2_graph_generalist"


@dataclass(frozen=True)
class GraphConfig:
    k: int = 5
    temperature: float = 2.0
    alpha: float = 0.85
    iters: int = 80
    seed_mode: str = "eff_rank"  # eff_rank, eff_norm, active_eff
    blend_knn: float = 0.25
    invert: bool = False


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def row_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    s = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.divide(1.0, s, out=np.zeros_like(s, dtype=float), where=s > 0)
    return sparse.diags(inv).dot(mat).tocsr()


def build_graph(X: np.ndarray, k: int, temperature: float) -> sparse.csr_matrix:
    Xn = l2_normalize(X)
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


def propagate(W: sparse.csr_matrix, y0: np.ndarray, seed_mask: np.ndarray, alpha: float, iters: int) -> np.ndarray:
    y = y0.copy()
    for _ in range(iters):
        y = alpha * W.dot(y) + (1 - alpha) * y0
        y[seed_mask] = y0[seed_mask]
    return y


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    z = np.load(DEFAULT_EMB, allow_pickle=True)
    X = z["embeddings"].astype(np.float64)
    node_ids = z["node_ids"].astype(str)
    manifest = pd.read_csv(DEFAULT_MANIFEST)
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    challenge_idx = np.array([id_to_idx[f"challenge::{rt}"] for rt in raw["rt_name"]], dtype=int)
    return raw, X, challenge_idx, manifest


def seed_values(eff: np.ndarray, active: np.ndarray, train_local_idx: np.ndarray, mode: str) -> np.ndarray:
    vals = np.zeros_like(eff, dtype=float)
    tr_eff = eff[train_local_idx]
    if mode == "eff_norm":
        vals[train_local_idx] = norm01(tr_eff)
    elif mode == "active_eff":
        vals[train_local_idx] = 0.65 * active[train_local_idx] + 0.35 * norm01(tr_eff)
    elif mode == "eff_rank":
        order = pd.Series(tr_eff).rank(method="average").to_numpy()
        vals[train_local_idx] = order / max(1, len(order))
    else:
        raise ValueError(mode)
    return vals


def knn_transfer(Xn: np.ndarray, query_global: np.ndarray, train_global: np.ndarray, train_eff: np.ndarray, k: int, temp: float) -> np.ndarray:
    sim = Xn[query_global] @ Xn[train_global].T
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    kk = min(k, sim.shape[1])
    top = np.argpartition(-sim, kth=kk-1, axis=1)[:, :kk]
    out = []
    for i in range(sim.shape[0]):
        idx = top[i]
        vals = sim[i, idx]
        w = np.maximum(vals - vals.min() + 1e-6, 1e-6) ** temp
        w = w / w.sum()
        out.append(float(np.dot(w, train_eff[idx])))
    return np.array(out, dtype=float)


def lofo_eval(raw: pd.DataFrame, X: np.ndarray, challenge_idx: np.ndarray, cfg: GraphConfig) -> np.ndarray:
    fam = raw["rt_family"].astype(str).to_numpy()
    eff = raw["pe_efficiency_pct"].to_numpy(float)
    active = raw["active"].to_numpy(int)
    W = build_graph(X, cfg.k, cfg.temperature)
    Xn = l2_normalize(X)
    pred = np.zeros(len(raw), dtype=float)
    for family in sorted(set(fam)):
        te = np.where(fam == family)[0]
        tr = np.where(fam != family)[0]
        y_seed_chal = seed_values(eff, active, tr, cfg.seed_mode)
        y0 = np.zeros(X.shape[0], dtype=float)
        seed_mask = np.zeros(X.shape[0], dtype=bool)
        y0[challenge_idx[tr]] = y_seed_chal[tr]
        seed_mask[challenge_idx[tr]] = True
        yp = propagate(W, y0, seed_mask, cfg.alpha, cfg.iters)
        graph_score = yp[challenge_idx[te]]
        # Keep scores on a global scale across folds; do not normalize within a
        # held-out family, because that erases between-family ordering.
        knn_score = knn_transfer(Xn, challenge_idx[te], challenge_idx[tr], norm01(eff[tr]), cfg.k, cfg.temperature)
        pred[te] = (1 - cfg.blend_knn) * graph_score + cfg.blend_knn * knn_score
        print(f"[LOFO] family={family} train={len(tr)} test={len(te)}")
    pred = norm01(pred)
    if cfg.invert:
        pred = norm01(-pred)
    return pred


def metrics(raw: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = raw["active"].to_numpy(int)
    eff = raw["pe_efficiency_pct"].to_numpy(float)
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw, X, challenge_idx, manifest = load()

    configs = []
    if args.quick:
        configs = [GraphConfig(), GraphConfig(invert=True)]
    else:
        for k in [3, 5, 8, 12, 20]:
            for temp in [1.0, 2.0, 4.0, 8.0]:
                for alpha in [0.65, 0.80, 0.90, 0.96]:
                    for mode in ["eff_rank", "eff_norm", "active_eff"]:
                        for blend in [0.0, 0.15, 0.30, 0.50]:
                            for inv in [False, True]:
                                configs.append(GraphConfig(k=k, temperature=temp, alpha=alpha, seed_mode=mode, blend_knn=blend, invert=inv))
    rows = []
    best = None
    best_pred = None
    for i, cfg in enumerate(configs, start=1):
        pred = lofo_eval(raw, X, challenge_idx, cfg)
        m = metrics(raw, pred)
        row = {**asdict(cfg), **m}
        rows.append(row)
        if best is None or m["cls"] > best["cls"]:
            best = row; best_pred = pred
            print(f"[BEST {i}/{len(configs)}] {row}")
    assert best is not None and best_pred is not None
    table = pd.DataFrame(rows).sort_values("cls", ascending=False)
    table.to_csv(args.output_dir / "phase2_graph_generalist_grid.csv", index=False)
    out = raw[["rt_name", "rt_family", "active", "pe_efficiency_pct"]].copy()
    out["phase2_graph_generalist_score"] = best_pred
    out.to_csv(args.output_dir / "oof_predictions_phase2_graph_generalist.csv", index=False)
    out[["rt_name", "phase2_graph_generalist_score"]].rename(columns={"phase2_graph_generalist_score":"predicted_score"}).to_csv(args.output_dir / "kaggle_submission_phase2_graph_generalist_oof_style.csv", index=False)
    (args.output_dir / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    report = ["# Phase 2 graph generalist\n\n", "No Doman lookup; seeds are training-fold observed PE efficiencies.\n\n", "## Best\n\n", pd.DataFrame([best]).to_markdown(index=False), "\n\n## Top 20\n\n", table.head(20).to_markdown(index=False), "\n\n## OOF\n\n", out.sort_values("phase2_graph_generalist_score", ascending=False).to_markdown(index=False)]
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")
    print("BEST", best)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
