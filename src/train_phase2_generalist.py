#!/usr/bin/env python3
"""Phase-2-oriented RT predictor.

This is intentionally different from the Phase-1 Doman-prior leaderboard model.
Phase 2 trains on the 57 public RTs and must predict unseen candidate RTs that
usually have no Doman/PubMed lookup.  Therefore this script uses sequence-derived
features only at prediction time:

- RT-core ESM2 embeddings (precomputed for the 57 public RTs; same embedder can
  be run on new FASTA/CSV candidates with src/embed_bigset_esm2.py-like logic).
- Similarity transfer from training RTs to held-out/new RTs.
- Family/global calibration learned inside each LOFO split.

Doman/external priors are NOT used as a prediction feature in the generalist
score.  They are reported as a Phase-1 oracle baseline elsewhere, but not relied
on for unseen RTs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMB = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"
DEFAULT_OUT = ROOT / "outputs" / "phase2_generalist"


@dataclass(frozen=True)
class Config:
    k: int = 5
    temperature: float = 4.0
    shrinkage: float = 0.20
    rank_weight: float = 0.60
    ridge_weight: float = 0.15
    use_family_prior: bool = True


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def load_challenge_embeddings(emb_path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    z = np.load(emb_path, allow_pickle=True)
    X_all = z["embeddings"].astype(np.float32)
    node_ids = z["node_ids"].astype(str)
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    idx = []
    missing = []
    for rt in raw["rt_name"]:
        nid = f"challenge::{rt}"
        if nid not in id_to_idx:
            missing.append(nid)
        else:
            idx.append(id_to_idx[nid])
    if missing:
        raise ValueError(f"Missing challenge embeddings: {missing[:5]}")
    X = X_all[np.array(idx)]
    return raw, l2_normalize(X)


def similarity_features(
    X_query: np.ndarray,
    X_train: np.ndarray,
    eff_train: np.ndarray,
    active_train: np.ndarray,
    family_train: np.ndarray,
    family_query: np.ndarray | None,
    cfg: Config,
) -> pd.DataFrame:
    """Build sequence-neighbor transfer features for query sequences."""
    sim = X_query @ X_train.T
    k = min(cfg.k, X_train.shape[0])
    top_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    rows = []
    global_eff = float(np.mean(eff_train))
    global_active = float(np.mean(active_train))
    fam_mean = pd.DataFrame({"family": family_train, "eff": eff_train}).groupby("family")["eff"].mean().to_dict()
    fam_active = pd.DataFrame({"family": family_train, "active": active_train}).groupby("family")["active"].mean().to_dict()
    for i in range(X_query.shape[0]):
        idx = top_idx[i]
        vals = sim[i, idx]
        order = np.argsort(-vals)
        idx = idx[order]
        vals = vals[order]
        # Shift cosine sims to be non-negative and accentuate nearest neighbors.
        weights = np.maximum(vals - np.min(vals) + 1e-6, 1e-6) ** cfg.temperature
        weights = weights / weights.sum()
        knn_eff = float(np.dot(weights, eff_train[idx]))
        knn_active = float(np.dot(weights, active_train[idx]))
        top1_eff = float(eff_train[idx[0]])
        top1_active = float(active_train[idx[0]])
        top1_sim = float(vals[0])
        mean_sim = float(vals.mean())
        max_pos_sim = float(sim[i, active_train > 0].max()) if np.any(active_train > 0) else 0.0
        max_neg_sim = float(sim[i, active_train <= 0].max()) if np.any(active_train <= 0) else 0.0
        same_family_eff = global_eff
        same_family_active = global_active
        if family_query is not None:
            fq = str(family_query[i])
            same_family_eff = float(fam_mean.get(fq, global_eff))
            same_family_active = float(fam_active.get(fq, global_active))
        rows.append(
            {
                "knn_eff": knn_eff,
                "knn_active": knn_active,
                "top1_eff": top1_eff,
                "top1_active": top1_active,
                "top1_sim": top1_sim,
                "mean_topk_sim": mean_sim,
                "max_pos_sim": max_pos_sim,
                "max_neg_sim": max_neg_sim,
                "pos_minus_neg_sim": max_pos_sim - max_neg_sim,
                "family_eff_prior": same_family_eff,
                "family_active_prior": same_family_active,
                "global_eff_prior": global_eff,
                "global_active_prior": global_active,
            }
        )
    return pd.DataFrame(rows)


def fit_ridge_rank(train_feat: pd.DataFrame, eff_train: np.ndarray):
    cols = list(train_feat.columns)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(train_feat[cols].to_numpy(float))
    y_rank = rankdata(eff_train, method="average") / len(eff_train)
    model = Ridge(alpha=2.0)
    model.fit(Xs, y_rank)
    return cols, scaler, model


def predict_split(
    X_train: np.ndarray,
    X_test: np.ndarray,
    eff_train: np.ndarray,
    active_train: np.ndarray,
    family_train: np.ndarray,
    family_test: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    # Query features for test against train.
    feat_test = similarity_features(X_test, X_train, eff_train, active_train, family_train, family_test, cfg)

    # For ridge calibration, build leave-one-out training features within the
    # training fold.  This avoids using each training point as its own neighbor.
    train_rows = []
    for i in range(X_train.shape[0]):
        mask = np.ones(X_train.shape[0], dtype=bool)
        mask[i] = False
        f = similarity_features(
            X_train[i : i + 1],
            X_train[mask],
            eff_train[mask],
            active_train[mask],
            family_train[mask],
            family_train[i : i + 1],
            cfg,
        )
        train_rows.append(f.iloc[0])
    feat_train = pd.DataFrame(train_rows).reset_index(drop=True)

    # Main robust score: shrink kNN transferred efficiency toward family/global
    # priors so isolated new RTs do not get absurd predictions.
    prior = feat_test["family_eff_prior"].to_numpy(float) if cfg.use_family_prior else feat_test["global_eff_prior"].to_numpy(float)
    knn_eff = feat_test["knn_eff"].to_numpy(float)
    transfer_eff = (1.0 - cfg.shrinkage) * knn_eff + cfg.shrinkage * prior

    # Convert transferred efficiency to a within-fold rank-like score.  Rank is
    # closer to CLS objective than raw regression.
    train_anchor = feat_train["knn_eff"].to_numpy(float)
    train_rank = rankdata(eff_train, method="average") / len(eff_train)
    iso = IsotonicRegression(out_of_bounds="clip")
    try:
        iso.fit(train_anchor, train_rank)
        rank_score = iso.predict(transfer_eff)
    except Exception:
        rank_score = norm01(transfer_eff)

    # Low-weight ridge on neighbor/family features for extra calibration.  Kept
    # small because 57 samples is too small for aggressive supervised learning.
    cols, scaler, ridge = fit_ridge_rank(feat_train, eff_train)
    ridge_score = ridge.predict(scaler.transform(feat_test[cols].to_numpy(float)))
    ridge_score = np.clip(ridge_score, 0, 1)

    # Active proxy from neighboring active labels; useful for PR-AUC but not the
    # sole objective.
    active_score = feat_test["knn_active"].to_numpy(float)

    pred = (
        cfg.rank_weight * rank_score
        + cfg.ridge_weight * ridge_score
        + (1.0 - cfg.rank_weight - cfg.ridge_weight) * active_score
    )
    return norm01(pred)


def lofo_predict(df: pd.DataFrame, X: np.ndarray, cfg: Config) -> np.ndarray:
    y_eff = df["pe_efficiency_pct"].to_numpy(float)
    y_active = df["active"].to_numpy(int)
    fam = df["rt_family"].astype(str).to_numpy()
    pred = np.zeros(len(df), dtype=float)
    logo = LeaveOneGroupOut()
    for fold, (tr, te) in enumerate(logo.split(X, y_active, groups=fam), start=1):
        pred[te] = predict_split(X[tr], X[te], y_eff[tr], y_active[tr], fam[tr], fam[te], cfg)
        print(f"[LOFO] fold={fold} family={fam[te][0]} train={len(tr)} test={len(te)}")
    return norm01(pred)


def evaluate(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = df["active"].to_numpy(int)
    eff = df["pe_efficiency_pct"].to_numpy(float)
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def grid_search(df: pd.DataFrame, X: np.ndarray) -> tuple[Config, pd.DataFrame, np.ndarray]:
    configs = []
    for k in [1, 2, 3, 5, 8, 12]:
        for temp in [1.0, 2.0, 4.0, 8.0]:
            for shrink in [0.0, 0.1, 0.2, 0.4, 0.6]:
                for rw in [0.45, 0.6, 0.75]:
                    for ridge_w in [0.0, 0.1, 0.2]:
                        if rw + ridge_w < 0.95:
                            configs.append(Config(k=k, temperature=temp, shrinkage=shrink, rank_weight=rw, ridge_weight=ridge_w))
    rows = []
    best_cfg = None
    best_pred = None
    best_cls = -1.0
    for n, cfg in enumerate(configs, start=1):
        pred = lofo_predict(df, X, cfg)
        metrics = evaluate(df, pred)
        row = {**asdict(cfg), **metrics}
        rows.append(row)
        if metrics["cls"] > best_cls:
            best_cls = metrics["cls"]
            best_cfg = cfg
            best_pred = pred
            print(f"[BEST {n}/{len(configs)}] {row}")
    assert best_cfg is not None and best_pred is not None
    return best_cfg, pd.DataFrame(rows).sort_values("cls", ascending=False), best_pred


def full_model_predict_training_scores(df: pd.DataFrame, X: np.ndarray, cfg: Config) -> np.ndarray:
    """Training-set self-diagnostic using leave-one-sample-out neighbors.

    For actual unseen Phase-2 candidates, call the same feature logic with
    candidate embeddings as X_query and all 57 public RTs as X_train.
    """
    eff = df["pe_efficiency_pct"].to_numpy(float)
    active = df["active"].to_numpy(int)
    fam = df["rt_family"].astype(str).to_numpy()
    rows = []
    for i in range(len(df)):
        mask = np.ones(len(df), dtype=bool); mask[i] = False
        pred = predict_split(X[mask], X[i:i+1], eff[mask], active[mask], fam[mask], fam[i:i+1], cfg)[0]
        rows.append(pred)
    return norm01(np.array(rows))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true", help="skip full grid; use a reasonable default config")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, X = load_challenge_embeddings(args.embeddings)
    if args.quick:
        cfg = Config(k=5, temperature=4.0, shrinkage=0.2, rank_weight=0.6, ridge_weight=0.15)
        oof = lofo_predict(df, X, cfg)
        grid = pd.DataFrame([{**asdict(cfg), **evaluate(df, oof)}])
    else:
        cfg, grid, oof = grid_search(df, X)

    metrics = evaluate(df, oof)
    out = df[["rt_name", "rt_family", "active", "pe_efficiency_pct"]].copy()
    out["phase2_generalist_score"] = oof
    out.to_csv(args.output_dir / "oof_predictions_phase2_generalist.csv", index=False)
    out[["rt_name", "phase2_generalist_score"]].rename(columns={"phase2_generalist_score": "predicted_score"}).to_csv(
        args.output_dir / "kaggle_submission_phase2_generalist_oof_style.csv", index=False
    )
    grid.to_csv(args.output_dir / "phase2_generalist_grid.csv", index=False)
    (args.output_dir / "best_config.json").write_text(json.dumps({"config": asdict(cfg), "metrics": metrics}, indent=2), encoding="utf-8")

    self_scores = full_model_predict_training_scores(df, X, cfg)
    full_diag = df[["rt_name", "rt_family", "active", "pe_efficiency_pct"]].copy()
    full_diag["full_train_leave_one_neighbor_score"] = self_scores
    full_diag.to_csv(args.output_dir / "full_train_self_diagnostic.csv", index=False)

    report = ["# Phase 2 generalist RT predictor\n\n"]
    report.append("This model intentionally avoids Doman lookup as a main signal, so it can score unseen RT sequences.\n\n")
    report.append("## Best config\n\n```json\n")
    report.append(json.dumps(asdict(cfg), indent=2))
    report.append("\n```\n\n## LOFO metrics\n\n")
    report.append(pd.DataFrame([metrics]).to_markdown(index=False))
    report.append("\n\n## Top grid configs\n\n")
    report.append(grid.head(20).to_markdown(index=False))
    report.append("\n\n## OOF predictions\n\n")
    report.append(out.sort_values("phase2_generalist_score", ascending=False).to_markdown(index=False))
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")

    print("BEST CONFIG", asdict(cfg))
    print("METRICS", metrics)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
