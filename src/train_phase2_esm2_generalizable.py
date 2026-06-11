#!/usr/bin/env python3
"""Generalizable Phase-2 RT predictor from ESM2 RT-core embeddings.

This is intentionally different from the Phase-1 Doman/external-prior scripts:

* training signal is only the public challenge labels/efficiencies;
* Doman/literature lookup tables are not used;
* predictions for new RTs are made from sequence-derived ESM2 embeddings, plus
  similarity-to-public-training prototypes and unlabeled UniProt RT family
  calibration;
* LOFO evaluation rebuilds prototypes/models inside each fold so the held-out
  family is not used as a labelled neighbour.

Typical use for public-only validation:

    python src/train_phase2_esm2_generalizable.py

For Phase-2 targets, first make sure the ESM2 embedding NPZ/manifest contains
both the 57 public RTs and the new target sequences (node ids are
``challenge::<rt_name>``), then run:

    python src/train_phase2_esm2_generalizable.py \
        --target data/raw/phase2_rt_sequences.csv \
        --embeddings data/external/rt_bigset_balanced/esm2_t6_8M_rtcore_phase2_embeddings.npz \
        --manifest data/external/rt_bigset_balanced/esm2_t6_8M_rtcore_phase2_embeddings.manifest.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, normalize_label, weighted_spearman

# macOS Accelerate/NumPy can emit spurious RuntimeWarnings from BLAS matmul on
# small finite matrices; downstream features are still imputed/validated.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data" / "raw" / "rt_sequences.csv"
DEFAULT_EMB = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"
DEFAULT_MANIFEST = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.manifest.csv"
DEFAULT_OUT = ROOT / "outputs" / "phase2_esm2_generalizable"

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO")
KNOWN_BIGSET_FAMILIES = [
    "Retroviral",
    "Retron",
    "LTR_Retrotransposon",
    "Group_II_Intron",
    "CRISPR-associated",
    "LINE_or_nonLTR",
    "Telomerase",
    "Unclassified_RT",
]


def find_col(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise ValueError(f"Missing required column. Tried {list(candidates)}; available={list(df.columns)}")
    return None


@dataclass(frozen=True)
class RtColumns:
    name: str
    seq: str | None
    family: str | None
    active: str | None
    efficiency: str | None


def detect_rt_columns(df: pd.DataFrame, require_label: bool) -> RtColumns:
    return RtColumns(
        name=find_col(df, ["rt_name", "name", "id", "rt"]),
        seq=find_col(df, ["sequence", "protein_sequence", "aa_sequence", "seq"], required=False),
        family=find_col(df, ["rt_family", "family", "lineage", "group"], required=False),
        active=find_col(df, ["active", "is_active", "label", "activity", "class"], required=require_label),
        efficiency=find_col(
            df,
            ["pe_efficiency_pct", "pe_efficiency", "efficiency", "prime_editing_efficiency", "pe_efficiency_percent"],
            required=False,
        ),
    )


def clean_seq(seq: str) -> str:
    seq = (seq or "").strip().upper().replace(" ", "").replace("*", "")
    return "".join(ch if ch in VALID_AA else "X" for ch in seq)


def seq_hash(seq: str) -> str:
    return hashlib.sha256(clean_seq(seq).encode()).hexdigest()[:20]


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def softmax(x: np.ndarray, temperature: float = 12.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    z = temperature * (x - np.max(x))
    e = np.exp(np.clip(z, -60, 60))
    s = e.sum()
    if s <= 0:
        return np.ones_like(e) / len(e)
    return e / s


def top_weighted_mean(values: np.ndarray, sims: np.ndarray, k: int) -> float:
    if len(values) == 0:
        return 0.0
    k = min(k, len(values))
    order = np.argsort(-sims)[:k]
    w = np.maximum(sims[order], 0.0) ** 4
    if w.sum() <= 1e-12:
        w = np.ones(k, dtype=float)
    return float(np.average(values[order], weights=w))


def safe_norm_eff(eff: np.ndarray, denom: float | None = None) -> tuple[np.ndarray, float]:
    eff = np.asarray(eff, dtype=float)
    if denom is None:
        denom = float(max(1.0, np.nanpercentile(eff, 95)))
    return np.clip(eff / denom, 0.0, 1.5), denom


@dataclass
class EmbeddingStore:
    X: np.ndarray
    Xn: np.ndarray
    node_ids: np.ndarray
    manifest: pd.DataFrame
    node_to_idx: dict[str, int]
    hash_to_indices: dict[str, list[int]]
    bigset_family_centroids: dict[str, np.ndarray]


def load_embedding_store(embeddings: Path, manifest_path: Path) -> EmbeddingStore:
    z = np.load(embeddings, allow_pickle=True)
    X = np.asarray(z["embeddings"], dtype=np.float64)
    node_ids = z["node_ids"].astype(str)
    manifest = pd.read_csv(manifest_path)
    if len(manifest) != len(node_ids):
        raise ValueError(f"manifest rows {len(manifest)} != embeddings rows {len(node_ids)}")
    manifest = manifest.copy()
    manifest["node_id"] = node_ids
    node_to_idx = {n: i for i, n in enumerate(node_ids)}
    hash_to_indices: dict[str, list[int]] = {}
    if "seq_hash" in manifest.columns:
        for i, h in enumerate(manifest["seq_hash"].fillna("").astype(str)):
            if h:
                hash_to_indices.setdefault(h, []).append(i)

    Xn = l2_normalize(X)
    bigset_family_centroids: dict[str, np.ndarray] = {}
    if "source" in manifest.columns and "family" in manifest.columns:
        fam_series = manifest["family"].fillna("").astype(str)
        src_series = manifest["source"].fillna("").astype(str)
        for fam in sorted(set(KNOWN_BIGSET_FAMILIES) | set(fam_series.unique())):
            mask = (src_series == "uniprot_bigset") & (fam_series == fam)
            if int(mask.sum()) < 3:
                continue
            c = Xn[mask.to_numpy()].mean(axis=0)
            c = c / max(np.linalg.norm(c), 1e-12)
            bigset_family_centroids[fam] = c
    return EmbeddingStore(X=X, Xn=Xn, node_ids=node_ids, manifest=manifest, node_to_idx=node_to_idx,
                          hash_to_indices=hash_to_indices, bigset_family_centroids=bigset_family_centroids)


def match_rows_to_embeddings(df: pd.DataFrame, cols: RtColumns, store: EmbeddingStore, role: str) -> np.ndarray:
    indices: list[int] = []
    missing: list[str] = []
    for _, row in df.iterrows():
        name = str(row[cols.name])
        candidates = [f"challenge::{name}", name]
        idx = None
        for node_id in candidates:
            if node_id in store.node_to_idx:
                idx = store.node_to_idx[node_id]
                break
        if idx is None and cols.seq is not None:
            h = seq_hash(str(row[cols.seq]))
            # Prefer challenge rows when a sequence hash is duplicated in UniProt.
            hits = store.hash_to_indices.get(h, [])
            challenge_hits = [i for i in hits if str(store.manifest.iloc[i].get("source", "")) == "challenge"]
            if challenge_hits:
                idx = challenge_hits[0]
            elif hits:
                idx = hits[0]
        if idx is None:
            missing.append(name)
        else:
            indices.append(int(idx))
    if missing:
        msg = "\n".join(missing[:20])
        raise ValueError(
            f"Could not find ESM2 embeddings for {len(missing)} {role} rows. First missing names:\n{msg}\n\n"
            "Regenerate a combined embedding file that includes these sequences, e.g. create a CSV containing "
            "public + Phase-2 target rows and run `python src/embed_bigset_esm2.py --challenge <combined.csv> "
            "--out data/external/rt_bigset_balanced/esm2_t6_8M_rtcore_phase2_embeddings.npz`."
        )
    return np.asarray(indices, dtype=int)


def sequence_features(df: pd.DataFrame, cols: RtColumns) -> pd.DataFrame:
    """Small target-safe sequence composition features (no labels/external lookups)."""
    out_rows: list[dict[str, float]] = []
    aa_order = list("ACDEFGHIKLMNPQRSTVWY")
    groups = {
        "hydrophobic": set("AILMFWYV"),
        "aromatic": set("FWY"),
        "positive": set("KRH"),
        "negative": set("DE"),
        "polar": set("STNQCY"),
        "small": set("ACDGNPSTV"),
        "gly_pro": set("GP"),
    }
    if cols.seq is None or cols.seq not in df.columns:
        return pd.DataFrame(0.0, index=np.arange(len(df)), columns=[f"aa_{a}" for a in aa_order])
    for seq0 in df[cols.seq].fillna("").astype(str):
        seq = clean_seq(seq0)
        n = max(1, len(seq))
        counts = {a: seq.count(a) / n for a in aa_order}
        feat: dict[str, float] = {f"aa_{a}": float(v) for a, v in counts.items()}
        feat["seq_len_log"] = float(np.log1p(len(seq)))
        feat["seq_len"] = float(len(seq))
        for name, chars in groups.items():
            feat[f"frac_{name}"] = float(sum(seq.count(c) for c in chars) / n)
        feat["net_charge_frac"] = feat["frac_positive"] - feat["frac_negative"]
        feat["yxdd_count"] = float(len(re.findall(r"[YF].DD", seq)))
        # Coarse low-dimensional dipeptide/group transitions.
        if len(seq) > 1:
            feat["frac_proline_after_gly"] = float(sum(1 for a, b in zip(seq, seq[1:]) if a == "G" and b == "P") / (len(seq) - 1))
            feat["frac_charged_pairs"] = float(sum(1 for a, b in zip(seq, seq[1:]) if a in "KRHDE" and b in "KRHDE") / (len(seq) - 1))
        else:
            feat["frac_proline_after_gly"] = 0.0
            feat["frac_charged_pairs"] = 0.0
        out_rows.append(feat)
    return pd.DataFrame(out_rows).fillna(0.0)


def motif_features(manifest_rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=np.arange(len(manifest_rows)))
    full_length = pd.to_numeric(manifest_rows.get("full_length", 0), errors="coerce").fillna(0).to_numpy(float)
    crop_start = pd.to_numeric(manifest_rows.get("crop_start", 0), errors="coerce").fillna(0).to_numpy(float)
    crop_end_s = pd.to_numeric(manifest_rows.get("crop_end", pd.Series(full_length)), errors="coerce")
    crop_end = crop_end_s.fillna(pd.Series(full_length, index=crop_end_s.index)).to_numpy(float)
    motif = manifest_rows.get("motif", pd.Series([""] * len(manifest_rows))).fillna("").astype(str)
    out["full_length_log"] = np.log1p(full_length)
    out["crop_len_log"] = np.log1p(np.maximum(crop_end - crop_start, 0))
    out["crop_fraction"] = np.divide(np.maximum(crop_end - crop_start, 0), np.maximum(full_length, 1))
    out["has_yxdd_motif"] = motif.str.contains(r"^[YF].DD$", regex=True).astype(float).to_numpy()
    for aa in ["A", "G", "V", "I", "L", "F", "Y"]:
        out[f"motif_pos2_{aa}"] = motif.str[1].eq(aa).astype(float).to_numpy()
    return out


def build_similarity_features(
    query_idx: np.ndarray,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    eff_train: np.ndarray,
    fam_train: np.ndarray,
    store: EmbeddingStore,
    query_family: np.ndarray | None,
    eff_denom: float | None = None,
) -> pd.DataFrame:
    """Features for query rows from labelled training prototypes only + unlabeled bigset centroids."""
    Xq = store.Xn[query_idx]
    Xt = store.Xn[train_idx]
    sims = Xq @ Xt.T if len(train_idx) else np.zeros((len(query_idx), 0), dtype=float)
    eff_norm, eff_denom = safe_norm_eff(eff_train, eff_denom)
    rows: list[dict[str, float]] = []

    unique_fams = sorted(set(map(str, fam_train)))
    fam_centroids: dict[str, np.ndarray] = {}
    fam_active: dict[str, float] = {}
    fam_eff: dict[str, float] = {}
    for fam in unique_fams:
        m = np.asarray(fam_train == fam)
        c = Xt[m].mean(axis=0)
        c = c / max(np.linalg.norm(c), 1e-12)
        fam_centroids[fam] = c
        fam_active[fam] = float(np.mean(y_train[m]))
        fam_eff[fam] = float(np.mean(eff_norm[m]))

    for qi in range(len(query_idx)):
        s = sims[qi]
        feat: dict[str, float] = {}
        if len(s):
            order = np.argsort(-s)
            feat["nn1_sim"] = float(s[order[0]])
            feat["nn1_active"] = float(y_train[order[0]])
            feat["nn1_eff_norm"] = float(eff_norm[order[0]])
            for k in [3, 5, 10, 20]:
                kk = min(k, len(s))
                oo = order[:kk]
                feat[f"knn{k}_mean_sim"] = float(np.mean(s[oo]))
                feat[f"knn{k}_active_mean"] = top_weighted_mean(y_train.astype(float), s, kk)
                feat[f"knn{k}_eff_norm_mean"] = top_weighted_mean(eff_norm, s, kk)
            pos = y_train.astype(bool)
            neg = ~pos
            feat["pos_top_sim"] = float(np.max(s[pos])) if pos.any() else 0.0
            feat["neg_top_sim"] = float(np.max(s[neg])) if neg.any() else 0.0
            feat["pos_minus_neg_top_sim"] = feat["pos_top_sim"] - feat["neg_top_sim"]
            feat["pos_top3_sim"] = float(np.mean(np.sort(s[pos])[-min(3, pos.sum()):])) if pos.any() else 0.0
            feat["neg_top3_sim"] = float(np.mean(np.sort(s[neg])[-min(3, neg.sum()):])) if neg.any() else 0.0
            feat["all_train_mean_sim"] = float(np.mean(s))
        else:
            for name in ["nn1_sim", "nn1_active", "nn1_eff_norm", "pos_top_sim", "neg_top_sim", "pos_minus_neg_top_sim", "pos_top3_sim", "neg_top3_sim", "all_train_mean_sim"]:
                feat[name] = 0.0
            for k in [3, 5, 10, 20]:
                feat[f"knn{k}_mean_sim"] = 0.0
                feat[f"knn{k}_active_mean"] = 0.0
                feat[f"knn{k}_eff_norm_mean"] = 0.0

        if fam_centroids:
            fam_names = list(fam_centroids)
            fam_sims = np.asarray([float(Xq[qi] @ fam_centroids[f]) for f in fam_names])
            w = softmax(fam_sims, temperature=10.0)
            feat["train_family_best_sim"] = float(np.max(fam_sims))
            feat["train_family_weighted_active"] = float(sum(w[j] * fam_active[f] for j, f in enumerate(fam_names)))
            feat["train_family_weighted_eff_norm"] = float(sum(w[j] * fam_eff[f] for j, f in enumerate(fam_names)))
            for fam in fam_names:
                key = re.sub(r"\W+", "_", fam).strip("_")
                feat[f"trainfam_sim_{key}"] = float(fam_sims[fam_names.index(fam)])
            if query_family is not None and str(query_family[qi]) in fam_centroids:
                qfam = str(query_family[qi])
                m = np.asarray(fam_train == qfam)
                feat["same_named_family_seen"] = 1.0
                feat["same_named_family_active_rate"] = float(np.mean(y_train[m]))
                feat["same_named_family_eff_norm"] = float(np.mean(eff_norm[m]))
                feat["same_named_family_sim"] = float(Xq[qi] @ fam_centroids[qfam])
            else:
                feat["same_named_family_seen"] = 0.0
                feat["same_named_family_active_rate"] = feat.get("train_family_weighted_active", 0.0)
                feat["same_named_family_eff_norm"] = feat.get("train_family_weighted_eff_norm", 0.0)
                feat["same_named_family_sim"] = feat.get("train_family_best_sim", 0.0)

        if store.bigset_family_centroids:
            bnames = [f for f in KNOWN_BIGSET_FAMILIES if f in store.bigset_family_centroids]
            bsims = np.asarray([float(Xq[qi] @ store.bigset_family_centroids[f]) for f in bnames])
            if len(bsims):
                best = int(np.argmax(bsims))
                feat["bigset_family_best_sim"] = float(bsims[best])
                # Similarity to public-active families via unlabeled family identity only.
                fam_prior_rates = {
                    "Retroviral": 0.0, "Retron": 0.0, "LTR_Retrotransposon": 0.0,
                    "Group_II_Intron": 0.0, "CRISPR-associated": 0.0,
                }
                for fam in fam_prior_rates:
                    m = np.asarray(fam_train == fam)
                    if m.any():
                        fam_prior_rates[fam] = float(np.mean(y_train[m]))
                bw = softmax(bsims, temperature=10.0)
                feat["bigset_weighted_public_family_active"] = float(
                    sum(bw[j] * fam_prior_rates.get(f, np.mean(y_train) if len(y_train) else 0.0) for j, f in enumerate(bnames))
                )
                for j, fam in enumerate(bnames):
                    key = re.sub(r"\W+", "_", fam).strip("_")
                    feat[f"bigsetfam_sim_{key}"] = float(bsims[j])
        rows.append(feat)

    sim_df = pd.DataFrame(rows).fillna(0.0)
    mf = motif_features(store.manifest.iloc[query_idx].reset_index(drop=True))
    return pd.concat([mf, sim_df.reset_index(drop=True)], axis=1)


def fit_pca(train_X: np.ndarray, max_components: int = 16) -> PCA:
    ncomp = max(1, min(max_components, train_X.shape[0] - 1, train_X.shape[1]))
    return PCA(n_components=ncomp, svd_solver="full", random_state=42).fit(train_X)


def add_pca_features(df: pd.DataFrame, pca: PCA, X_raw: np.ndarray) -> pd.DataFrame:
    pcs = pca.transform(X_raw)
    pc_df = pd.DataFrame(pcs, columns=[f"esm2_pc{i+1}" for i in range(pcs.shape[1])])
    return pd.concat([df.reset_index(drop=True), pc_df.reset_index(drop=True)], axis=1)


def rank01(values: pd.Series | np.ndarray) -> np.ndarray:
    s = pd.Series(values).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if len(s) <= 1:
        return np.full(len(s), 0.5, dtype=float)
    return s.rank(method="average", pct=True).to_numpy(float)


def phase2_component_blend(frame: pd.DataFrame) -> np.ndarray:
    """Fixed, target-safe rank blend selected from LOFO diagnostics.

    It deliberately emphasizes prototype/family-efficiency calibration rather
    than direct external priors.  Scores are ranks within the prediction batch,
    which is what the challenge metric mostly rewards.
    """
    weighted = np.zeros(len(frame), dtype=float)
    for col, weight in [
        ("train_family_weighted_eff_norm", 0.40),
        ("knn10_active_mean", 0.20),
        ("knn5_active_mean", 0.20),
        ("pos_minus_neg_top_sim", 0.20),
    ]:
        weighted += weight * rank01(frame[col] if col in frame.columns else np.zeros(len(frame)))
    return np.clip(weighted, 0.0, 1.0)


def make_models(random_state: int = 42):
    clf_lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", C=0.5, random_state=random_state)),
    ])
    clf_et = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=random_state)),
    ])
    clf_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=random_state + 1)),
    ])
    reg_ridge = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=10.0, random_state=random_state)),
    ])
    reg_et = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features="sqrt", random_state=random_state)),
    ])
    reg_rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("reg", RandomForestRegressor(n_estimators=240, min_samples_leaf=2, max_features="sqrt", random_state=random_state + 2)),
    ])
    return [clf_lr, clf_et, clf_rf], [reg_ridge, reg_et, reg_rf]


def train_feature_matrix_for_fit(
    train_idx: np.ndarray,
    y: np.ndarray,
    eff: np.ndarray,
    fam: np.ndarray,
    store: EmbeddingStore,
    eff_denom: float,
) -> pd.DataFrame:
    """Out-of-neighbour training features: each row excludes itself from labelled prototypes."""
    frames = []
    for pos, idx in enumerate(train_idx):
        proto_mask = np.ones(len(train_idx), dtype=bool)
        proto_mask[pos] = False
        proto_idx = train_idx[proto_mask]
        frame = build_similarity_features(
            np.asarray([idx]), proto_idx, y[proto_mask], eff[proto_mask], fam[proto_mask], store,
            query_family=np.asarray([fam[pos]]), eff_denom=eff_denom,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).fillna(0.0)


def fit_predict_fold(train_pos: np.ndarray, test_pos: np.ndarray, emb_idx: np.ndarray, train_df: pd.DataFrame,
                     cols: RtColumns, store: EmbeddingStore) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    y_all = train_df[cols.active].to_numpy(dtype=int)
    eff_all = train_df[cols.efficiency].fillna(0).to_numpy(float) if cols.efficiency else y_all.astype(float)
    fam_all = train_df[cols.family].fillna("Unknown").astype(str).to_numpy() if cols.family else np.array(["Unknown"] * len(train_df))

    y_tr = y_all[train_pos]
    eff_tr = eff_all[train_pos]
    fam_tr = fam_all[train_pos]
    train_emb_idx = emb_idx[train_pos]
    test_emb_idx = emb_idx[test_pos]
    _, eff_denom = safe_norm_eff(eff_tr)

    pca = fit_pca(store.X[train_emb_idx], max_components=16)
    X_fit = train_feature_matrix_for_fit(train_emb_idx, y_tr, eff_tr, fam_tr, store, eff_denom)
    X_fit = add_pca_features(X_fit, pca, store.X[train_emb_idx])
    seq_all = sequence_features(train_df, cols)
    X_fit = pd.concat([X_fit.reset_index(drop=True), seq_all.iloc[train_pos].reset_index(drop=True)], axis=1)

    X_test = build_similarity_features(
        test_emb_idx, train_emb_idx, y_tr, eff_tr, fam_tr, store,
        query_family=fam_all[test_pos], eff_denom=eff_denom,
    )
    X_test = add_pca_features(X_test, pca, store.X[test_emb_idx])
    X_test = pd.concat([X_test.reset_index(drop=True), seq_all.iloc[test_pos].reset_index(drop=True)], axis=1)
    X_test = X_test.reindex(columns=X_fit.columns, fill_value=0.0)

    clf_models, reg_models = make_models()
    clf_preds = []
    for model in clf_models:
        model.fit(X_fit, y_tr)
        clf_preds.append(model.predict_proba(X_test)[:, 1])
    clf_pred = np.mean(np.vstack(clf_preds), axis=0)

    eff_norm, _ = safe_norm_eff(eff_tr, eff_denom)
    reg_target = np.log1p(eff_norm)
    reg_preds = []
    for model in reg_models:
        model.fit(X_fit, reg_target)
        reg_preds.append(np.expm1(model.predict(X_test)))
    reg_pred = np.clip(np.mean(np.vstack(reg_preds), axis=0), 0.0, 1.5)

    family_cal = X_test.get("train_family_weighted_active", pd.Series(np.mean(y_tr), index=X_test.index)).to_numpy(float)
    knn_cal = X_test.get("knn5_active_mean", pd.Series(np.mean(y_tr), index=X_test.index)).to_numpy(float)
    diag = X_test.copy()
    diag["clf_score"] = clf_pred
    diag["eff_score_norm"] = reg_pred
    diag["family_calibration"] = family_cal
    diag["knn_calibration"] = knn_cal
    pred = phase2_component_blend(diag)
    diag["phase2_score"] = pred
    return pred, diag, list(X_fit.columns)


def evaluate_lofo(train_df: pd.DataFrame, cols: RtColumns, emb_idx: np.ndarray, store: EmbeddingStore) -> tuple[pd.DataFrame, dict]:
    y = train_df[cols.active].to_numpy(dtype=int)
    eff = train_df[cols.efficiency].fillna(0).to_numpy(float) if cols.efficiency else y.astype(float)
    fam = train_df[cols.family].fillna("Unknown").astype(str).to_numpy() if cols.family else np.array(["Unknown"] * len(train_df))
    scores = np.zeros(len(train_df), dtype=float)
    fold_rows = []
    diag_frames = []
    feature_cols: list[str] = []

    for family in sorted(set(fam)):
        test_pos = np.where(fam == family)[0]
        train_pos = np.where(fam != family)[0]
        pred, diag, feature_cols = fit_predict_fold(train_pos, test_pos, emb_idx, train_df, cols, store)
        scores[test_pos] = pred
        diag.insert(0, cols.name, train_df.iloc[test_pos][cols.name].to_numpy())
        diag.insert(1, "heldout_family", family)
        diag_frames.append(diag)
        fold_pr = float(average_precision_score(y[test_pos], pred)) if len(set(y[test_pos])) > 1 else None
        fold_rows.append({
            "family": family,
            "n_test": int(len(test_pos)),
            "n_train": int(len(train_pos)),
            "n_active_test": int(y[test_pos].sum()),
            "mean_pred": float(np.mean(pred)),
            "fold_pr_auc_if_defined": fold_pr,
        })
        print(f"[LOFO] family={family:>20} train={len(train_pos):2d} test={len(test_pos):2d} active_test={int(y[test_pos].sum()):2d}")

    diagnostics = pd.concat(diag_frames, ignore_index=True) if diag_frames else pd.DataFrame()
    if not diagnostics.empty:
        # Re-rank component blend globally across all OOF rows; folds supplied only
        # leakage-safe components, and the final challenge objective is rank-based.
        global_scores = phase2_component_blend(diagnostics)
        name_to_score = dict(zip(diagnostics[cols.name].astype(str), global_scores))
        scores = np.asarray([name_to_score[str(n)] for n in train_df[cols.name]], dtype=float)
        diagnostics["phase2_score"] = global_scores
    pr = float(average_precision_score(y, scores))
    ws = weighted_spearman(scores, eff, y)
    metrics = {
        "n_samples": int(len(train_df)),
        "n_families": int(len(set(fam))),
        "n_model_features": int(len(feature_cols)),
        "pr_auc": pr,
        "weighted_spearman": ws,
        "cls": cls_score(pr, ws),
        "folds": fold_rows,
    }
    oof = train_df[[cols.name]].copy()
    if cols.family:
        oof[cols.family] = train_df[cols.family]
    oof[cols.active] = y
    if cols.efficiency:
        oof[cols.efficiency] = eff
    oof["predicted_score"] = scores
    return oof, {"metrics": metrics, "diagnostics": diagnostics}


def fit_predict_targets(train_df: pd.DataFrame, target_df: pd.DataFrame, cols: RtColumns, target_cols: RtColumns,
                        train_emb_idx: np.ndarray, target_emb_idx: np.ndarray, store: EmbeddingStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = train_df[cols.active].to_numpy(dtype=int)
    eff = train_df[cols.efficiency].fillna(0).to_numpy(float) if cols.efficiency else y.astype(float)
    fam = train_df[cols.family].fillna("Unknown").astype(str).to_numpy() if cols.family else np.array(["Unknown"] * len(train_df))
    target_fam = target_df[target_cols.family].fillna("Unknown").astype(str).to_numpy() if target_cols.family else np.array(["Unknown"] * len(target_df))
    _, eff_denom = safe_norm_eff(eff)

    pca = fit_pca(store.X[train_emb_idx], max_components=16)
    X_fit = train_feature_matrix_for_fit(train_emb_idx, y, eff, fam, store, eff_denom)
    X_fit = add_pca_features(X_fit, pca, store.X[train_emb_idx])
    X_fit = pd.concat([X_fit.reset_index(drop=True), sequence_features(train_df, cols).reset_index(drop=True)], axis=1)
    X_target = build_similarity_features(target_emb_idx, train_emb_idx, y, eff, fam, store, query_family=target_fam, eff_denom=eff_denom)
    X_target = add_pca_features(X_target, pca, store.X[target_emb_idx])
    X_target = pd.concat([X_target.reset_index(drop=True), sequence_features(target_df, target_cols).reset_index(drop=True)], axis=1)
    X_target = X_target.reindex(columns=X_fit.columns, fill_value=0.0)

    clf_models, reg_models = make_models()
    clf_preds = []
    for model in clf_models:
        model.fit(X_fit, y)
        clf_preds.append(model.predict_proba(X_target)[:, 1])
    clf_pred = np.mean(np.vstack(clf_preds), axis=0)
    eff_norm, _ = safe_norm_eff(eff, eff_denom)
    reg_target = np.log1p(eff_norm)
    reg_preds = []
    for model in reg_models:
        model.fit(X_fit, reg_target)
        reg_preds.append(np.expm1(model.predict(X_target)))
    reg_pred = np.clip(np.mean(np.vstack(reg_preds), axis=0), 0.0, 1.5)
    family_cal = X_target.get("train_family_weighted_active", pd.Series(np.mean(y), index=X_target.index)).to_numpy(float)
    knn_cal = X_target.get("knn5_active_mean", pd.Series(np.mean(y), index=X_target.index)).to_numpy(float)

    diag = X_target.copy()
    diag.insert(0, target_cols.name, target_df[target_cols.name].to_numpy())
    if target_cols.family:
        diag.insert(1, target_cols.family, target_df[target_cols.family].to_numpy())
    diag["clf_score"] = clf_pred
    diag["eff_score_norm"] = reg_pred
    diag["family_calibration"] = family_cal
    diag["knn_calibration"] = knn_cal
    pred = phase2_component_blend(diag)
    diag["phase2_score"] = pred
    out = target_df[[target_cols.name]].copy()
    out["predicted_score"] = pred
    return out, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="Public labelled RT CSV (57 rows for Phase 2).")
    ap.add_argument("--target", type=Path, default=None, help="Optional unseen Phase-2 RT CSV to predict.")
    ap.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(args.train)
    cols = detect_rt_columns(train_df, require_label=True)
    train_df = train_df.copy()
    train_df[cols.active] = normalize_label(train_df[cols.active])
    if cols.efficiency is None:
        train_df["_efficiency_proxy"] = train_df[cols.active].astype(float)
        cols = RtColumns(cols.name, cols.seq, cols.family, cols.active, "_efficiency_proxy")

    store = load_embedding_store(args.embeddings, args.manifest)
    train_emb_idx = match_rows_to_embeddings(train_df, cols, store, "training")

    print("Running leakage-safe LOFO evaluation...")
    oof, eval_payload = evaluate_lofo(train_df, cols, train_emb_idx, store)
    oof.to_csv(args.output_dir / "phase2_lofo_oof_predictions.csv", index=False)
    eval_payload["diagnostics"].to_csv(args.output_dir / "phase2_lofo_diagnostics.csv", index=False)
    metrics = eval_payload["metrics"]
    (args.output_dir / "phase2_lofo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    target_msg = "No target CSV supplied; wrote LOFO outputs only."
    if args.target is not None:
        target_df = pd.read_csv(args.target)
        target_cols = detect_rt_columns(target_df, require_label=False)
        target_emb_idx = match_rows_to_embeddings(target_df, target_cols, store, "target")
        pred, diag = fit_predict_targets(train_df, target_df, cols, target_cols, train_emb_idx, target_emb_idx, store)
        pred.to_csv(args.output_dir / "phase2_target_predictions.csv", index=False)
        pred.to_csv(args.output_dir / "kaggle_submission_phase2_esm2_generalizable.csv", index=False)
        diag.to_csv(args.output_dir / "phase2_target_diagnostics.csv", index=False)
        target_msg = f"Target predictions -> {args.output_dir / 'kaggle_submission_phase2_esm2_generalizable.csv'}"

    report = [
        "# Phase-2 ESM2 generalizable model\n\n",
        "This model uses public labels/efficiencies, ESM2 RT-core embeddings, similarity-to-training prototypes, ",
        "and unlabeled UniProt bigset family centroids. It does **not** use Doman/external lookup priors.\n\n",
        "## LOFO metrics\n\n",
        pd.DataFrame([metrics]).drop(columns=["folds"]).to_markdown(index=False),
        "\n\n## Fold summary\n\n",
        pd.DataFrame(metrics["folds"]).to_markdown(index=False),
        "\n\n## Outputs\n\n",
        f"- OOF: `{args.output_dir / 'phase2_lofo_oof_predictions.csv'}`\n",
        f"- Diagnostics: `{args.output_dir / 'phase2_lofo_diagnostics.csv'}`\n",
        f"- Metrics: `{args.output_dir / 'phase2_lofo_metrics.json'}`\n",
        f"- {target_msg}\n",
    ]
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "folds"}, indent=2))
    print(target_msg)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
