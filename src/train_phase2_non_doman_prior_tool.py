#!/usr/bin/env python3
"""Non-Doman Phase-2 prior tool.

Purpose
-------
Build a Phase-2-deployable RT scoring model that **does not use Doman 2023**.

This script uses the pre-Doman `external_prior_seed_v3.csv` only as a
train-time teacher signal.  At prediction time the student uses sequence-
derived features:

- ESM2 embeddings from the official/public RT sequences
- phylogenetic features generated tonight (`data/derived/phylogenetic_features.csv`)
- non-Doman v6 biochemical/UniProt numeric features
- non-Doman UniProt bigset similarity features
- optional family one-hot features for diagnostics

Important leakage rule
----------------------
Columns and files with `doman` in the name are explicitly excluded.  The v3
teacher is pre-Doman curated external PE/scaffold evidence, not Doman Fig. 1C /
Table S1.

The main metric is still local LOFO on the 57 public RTs.  That is an imperfect
proxy for Phase 2, but it is much closer than direct RT-name lookup.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "phase2_non_doman_v3_tool"
V3_PRIOR = ROOT / "data" / "curated" / "external_prior_seed_v3.csv"
FORBIDDEN_TOKEN = "doman"


@dataclass(frozen=True)
class Config:
    pca_dim: int = 16
    teacher_weight: float = 0.35
    active_weight: float = 0.25
    model: str = "ridge"  # ridge, rf, gbr
    use_phylo: bool = True
    use_v6_numeric: bool = True
    use_bigset: bool = False
    use_family: bool = False
    invert_score: bool = False


def norm01(x: Iterable[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def rank01(x: Iterable[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return rankdata(x, method="average") / len(x)


def sequence_features(seq: str) -> dict[str, float]:
    seq = str(seq).upper()
    n = max(1, len(seq))
    aa_sets = {
        "hydrophobic": set("AILMFWVY"),
        "charged": set("DEKRH"),
        "acidic": set("DE"),
        "basic": set("KRH"),
        "polar": set("STNQCY"),
        "small": set("AGSTP"),
    }
    row = {
        "seq_len_log": float(np.log1p(n)),
        "has_yxdd": float(any(seq[i] in "YF" and seq[i + 2 : i + 4] == "DD" for i in range(max(0, n - 3)))),
    }
    for name, aas in aa_sets.items():
        row[f"aa_{name}_frac"] = sum(a in aas for a in seq) / n
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        row[f"aa_{aa}_frac"] = seq.count(aa) / n
    return row


def load_raw_esm2(raw: pd.DataFrame) -> pd.DataFrame:
    z = np.load(ROOT / "data" / "raw" / "esm2_embeddings.npz", allow_pickle=True)
    names = z["names"].astype(str)
    emb = z["embeddings"].astype(float)
    out = pd.DataFrame(emb, columns=[f"esm2_{i}" for i in range(emb.shape[1])])
    out["rt_name"] = names
    # Keep only public RT rows, in case future files contain more.
    return raw[["rt_name"]].merge(out, on="rt_name", how="left")


def load_bigset_similarity() -> pd.DataFrame:
    path = ROOT / "data" / "derived" / "rt_to_centroid_similarity.csv"
    if not path.exists():
        return pd.DataFrame(columns=["rt_name"])
    df = pd.read_csv(path)
    if "query" in df.columns:
        # Current MMseqs output is row=query, columns=centroids.
        out = df.rename(columns={"query": "rt_name"}).copy()
        for col in list(out.columns):
            if col != "rt_name":
                out = out.rename(columns={col: f"bigset_sim_{col}"})
        return out
    # Older accidental shape: index=query, columns=centroids.
    df = pd.read_csv(path, index_col=0)
    df.columns = [f"bigset_sim_{i}" for i in range(df.shape[1])]
    df["rt_name"] = df.index
    return df.reset_index(drop=True)


def safe_numeric_columns(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    cols = []
    for col in df.columns:
        lc = col.lower()
        if col in exclude or FORBIDDEN_TOKEN in lc:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def assert_non_doman(feature_cols: list[str], used_paths: list[Path]) -> None:
    bad_cols = [c for c in feature_cols if FORBIDDEN_TOKEN in c.lower()]
    bad_paths = [str(p) for p in used_paths if FORBIDDEN_TOKEN in str(p).lower()]
    # The repository can contain Doman files; this check is for files actually used.
    # v3 prior path does not contain Doman.
    if bad_cols or bad_paths:
        raise RuntimeError(f"Doman leakage detected: columns={bad_cols}, paths={bad_paths}")


def build_table() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    prior = pd.read_csv(V3_PRIOR)[["rt_name", "external_prior_score", "external_evidence_type"]]
    if any(FORBIDDEN_TOKEN in str(x).lower() for x in prior.get("external_evidence_type", [])):
        raise RuntimeError("external_prior_seed_v3 appears contaminated with Doman evidence types")

    df = raw[["rt_name", "sequence", "rt_family", "active", "pe_efficiency_pct", "protein_length_aa"]].copy()
    df = df.merge(prior, on="rt_name", how="left")
    df["external_prior_score"] = df["external_prior_score"].fillna(0.12)

    feature_frames = []
    feature_cols: list[str] = []

    esm = load_raw_esm2(raw)
    feature_frames.append(esm)
    feature_cols += [c for c in esm.columns if c.startswith("esm2_")]

    seq_feat = pd.DataFrame([sequence_features(s) for s in df["sequence"]])
    seq_feat.insert(0, "rt_name", df["rt_name"].values)
    feature_frames.append(seq_feat)
    feature_cols += [c for c in seq_feat.columns if c != "rt_name"]

    phylo_path = ROOT / "data" / "derived" / "phylogenetic_features.csv"
    if phylo_path.exists():
        phylo = pd.read_csv(phylo_path)
        feature_frames.append(phylo)
        feature_cols += safe_numeric_columns(phylo, {"rt_name"})

    v6_path = ROOT / "data" / "processed" / "feature_matrix_v6.csv"
    if v6_path.exists():
        v6 = pd.read_csv(v6_path)
        v6_numeric = ["rt_name"] + safe_numeric_columns(
            v6,
            {
                "sequence",
                "active",
                "pe_efficiency_pct",
                "protein_length_aa",  # use raw canonical column instead
            },
        )
        # Prefix to make provenance explicit and avoid collisions.
        v6 = v6[v6_numeric].copy()
        v6 = v6.rename(columns={c: f"v6_{c}" for c in v6.columns if c != "rt_name"})
        feature_frames.append(v6)
        feature_cols += [c for c in v6.columns if c != "rt_name"]

    big = load_bigset_similarity()
    if len(big.columns) > 1:
        feature_frames.append(big)
        feature_cols += [c for c in big.columns if c != "rt_name"]

    fam = pd.get_dummies(df["rt_family"], prefix="family")
    fam.insert(0, "rt_name", df["rt_name"].values)
    feature_frames.append(fam)
    feature_cols += [c for c in fam.columns if c != "rt_name"]

    for frame in feature_frames:
        df = df.merge(frame, on="rt_name", how="left")

    # de-duplicate while preserving order
    seen = set()
    feature_cols = [c for c in feature_cols if not (c in seen or seen.add(c))]
    assert_non_doman(feature_cols, [V3_PRIOR, ROOT / "data" / "raw" / "esm2_embeddings.npz", phylo_path, v6_path])

    groups = {
        "esm2": sum(c.startswith("esm2_") for c in feature_cols),
        "seq": sum(c.startswith("aa_") or c in {"seq_len_log", "has_yxdd"} for c in feature_cols),
        "phylo": sum(c in {"dist_to_baseline", "dist_to_best_wildtype", "dist_to_retroviral", "mean_dist_to_all", "min_dist_to_any", "branch_length", "depth_from_root", "avg_conservation", "n_gaps", "gap_fraction"} for c in feature_cols),
        "v6_numeric_non_doman": sum(c.startswith("v6_") for c in feature_cols),
        "bigset": sum(c.startswith("bigset_sim_") for c in feature_cols),
        "family": sum(c.startswith("family_") for c in feature_cols),
    }
    return df, feature_cols, groups


def select_cols(feature_cols: list[str], cfg: Config) -> list[str]:
    cols = []
    for c in feature_cols:
        if c.startswith("family_") and not cfg.use_family:
            continue
        if c.startswith("bigset_sim_") and not cfg.use_bigset:
            continue
        if c.startswith("v6_") and not cfg.use_v6_numeric:
            continue
        phylo_names = {"dist_to_baseline", "dist_to_best_wildtype", "dist_to_retroviral", "mean_dist_to_all", "min_dist_to_any", "branch_length", "depth_from_root", "avg_conservation", "n_gaps", "gap_fraction"}
        if c in phylo_names and not cfg.use_phylo:
            continue
        cols.append(c)
    return cols


def make_reg(model: str) -> Pipeline:
    if model == "rf":
        est = RandomForestRegressor(n_estimators=260, min_samples_leaf=3, random_state=42)
    elif model == "gbr":
        est = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.035, random_state=42)
    else:
        est = Ridge(alpha=8.0)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", est)])


def make_clf() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", ExtraTreesClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced", random_state=42)),
    ])


def featurize_split(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], pca_dim: int) -> tuple[np.ndarray, np.ndarray]:
    esm_cols = [c for c in cols if c.startswith("esm2_")]
    other_cols = [c for c in cols if c not in esm_cols]

    blocks_tr = []
    blocks_te = []
    if esm_cols:
        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        Xtr_esm = scaler.fit_transform(imp.fit_transform(train[esm_cols].replace([np.inf, -np.inf], np.nan)))
        Xte_esm = scaler.transform(imp.transform(test[esm_cols].replace([np.inf, -np.inf], np.nan)))
        ncomp = max(1, min(pca_dim, Xtr_esm.shape[0] - 1, Xtr_esm.shape[1]))
        pca = PCA(n_components=ncomp, random_state=42, svd_solver="full")
        blocks_tr.append(pca.fit_transform(Xtr_esm))
        blocks_te.append(pca.transform(Xte_esm))
    if other_cols:
        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        blocks_tr.append(scaler.fit_transform(imp.fit_transform(train[other_cols].replace([np.inf, -np.inf], np.nan))))
        blocks_te.append(scaler.transform(imp.transform(test[other_cols].replace([np.inf, -np.inf], np.nan))))
    return np.hstack(blocks_tr), np.hstack(blocks_te)


def lofo(df: pd.DataFrame, feature_cols: list[str], cfg: Config) -> np.ndarray:
    fam = df["rt_family"].astype(str).to_numpy()
    pred = np.zeros(len(df), dtype=float)
    cols = select_cols(feature_cols, cfg)
    for family in sorted(set(fam)):
        train = df[fam != family].copy()
        test = df[fam == family].copy()
        Xtr, Xte = featurize_split(train, test, cols, cfg.pca_dim)

        y_eff = rank01(train["pe_efficiency_pct"].fillna(0).to_numpy(float))
        y_teacher = rank01(train["external_prior_score"].fillna(0.12).to_numpy(float))
        y_active = train["active"].to_numpy(int)

        eff_model = make_reg(cfg.model)
        teacher_model = make_reg(cfg.model)
        active_model = make_clf()
        eff_model.fit(Xtr, y_eff)
        teacher_model.fit(Xtr, y_teacher)
        active_model.fit(Xtr, y_active)

        eff_s = norm01(eff_model.predict(Xte))
        teacher_s = norm01(teacher_model.predict(Xte))
        active_s = active_model.predict_proba(Xte)[:, 1]
        w_eff = max(0.0, 1.0 - cfg.teacher_weight - cfg.active_weight)
        fold_pred = w_eff * eff_s + cfg.teacher_weight * teacher_s + cfg.active_weight * active_s
        pred[fam == family] = fold_pred
    pred = norm01(pred)
    if cfg.invert_score:
        pred = 1.0 - pred
    return pred


def score(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = df["active"].to_numpy(int)
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(float)
    pr = float(average_precision_score(y, pred))
    ws = float(weighted_spearman(pred, eff, y))
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": float(cls_score(pr, ws))}


def config_grid(quick: bool) -> list[Config]:
    if quick:
        return [
            Config(pca_dim=16, teacher_weight=0.35, active_weight=0.25, model="ridge", use_phylo=True, use_v6_numeric=True, use_bigset=False, use_family=False, invert_score=False),
            Config(pca_dim=16, teacher_weight=0.35, active_weight=0.25, model="ridge", use_phylo=True, use_v6_numeric=True, use_bigset=False, use_family=False, invert_score=True),
        ]
    configs = []
    for pca in [8, 16, 32]:
        for tw in [0.0, 0.2, 0.35, 0.5, 0.65]:
            for aw in [0.0, 0.2, 0.35]:
                if tw + aw > 0.9:
                    continue
                for model in ["ridge", "rf", "gbr"]:
                    for use_phylo in [True]:
                        for use_v6 in [False, True]:
                            for use_bigset in [False, True]:
                                for use_family in [False, True]:
                                    for inv in [False, True]:
                                        configs.append(Config(pca, tw, aw, model, use_phylo, use_v6, use_bigset, use_family, inv))
    return configs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols, groups = build_table()
    configs = config_grid(args.quick)
    rows = []
    best = None
    best_pred = None
    for i, cfg in enumerate(configs, start=1):
        pred = lofo(df, feature_cols, cfg)
        m = score(df, pred)
        row = {**asdict(cfg), **m, "n_features_selected": len(select_cols(feature_cols, cfg))}
        rows.append(row)
        if best is None or row["cls"] > best["cls"]:
            best = row
            best_pred = pred
            print(f"[BEST {i}/{len(configs)}] {row}")

    assert best is not None and best_pred is not None
    grid = pd.DataFrame(rows).sort_values("cls", ascending=False)
    grid.to_csv(args.output_dir / "non_doman_v3_tool_grid.csv", index=False)

    out = df[["rt_name", "rt_family", "active", "pe_efficiency_pct", "external_prior_score", "external_evidence_type"]].copy()
    out["non_doman_phase2_score"] = best_pred
    out.to_csv(args.output_dir / "oof_predictions_non_doman_v3_tool.csv", index=False)
    out[["rt_name", "non_doman_phase2_score"]].rename(columns={"non_doman_phase2_score": "predicted_score"}).to_csv(args.output_dir / "kaggle_submission_oof_style.csv", index=False)

    meta = {
        "purpose": "Phase2 deployable non-Doman student distilled from external_prior_seed_v3 plus sequence/phylo/v6/bigset features",
        "teacher": str(V3_PRIOR.relative_to(ROOT)),
        "explicitly_excludes": "any feature/file column containing 'doman'; v4/v5 Doman prior files are not used",
        "feature_group_counts": groups,
        "best": best,
        "top10": grid.head(10).to_dict(orient="records"),
    }
    (args.output_dir / "best_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    report = [
        "# Phase2 non-Doman v3 prior tool\n\n",
        "This model uses `external_prior_seed_v3.csv` as a train-time teacher and explicitly avoids Doman v4/v5 evidence.\n\n",
        "## Feature groups\n\n",
        pd.DataFrame([groups]).to_markdown(index=False),
        "\n\n## Best config\n\n",
        pd.DataFrame([best]).to_markdown(index=False),
        "\n\n## Top 20 configs\n\n",
        grid.head(20).to_markdown(index=False),
        "\n\n## OOF predictions, sorted\n\n",
        out.sort_values("non_doman_phase2_score", ascending=False).to_markdown(index=False),
        "\n",
    ]
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")
    print("BEST", best)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
