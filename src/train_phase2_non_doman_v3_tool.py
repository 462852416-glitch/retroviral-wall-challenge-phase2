#!/usr/bin/env python3
"""Build a non-Doman Phase-2 RT activity tool.

This is the tool zsj asked for after noticing that pre-Doman
`external_prior_v3` already reached CLS ~0.93 locally: use that pre-Doman
external prior as the knowledge teacher, then train/evaluate deployable students
that can run on sequence/annotation/phylogeny features instead of Doman lookup.

Leakage rules
-------------
- Do NOT read v4/v5 Doman prior files.
- Do NOT use `data/curated/doman_2023_table_s1_rt_screen_evidence.csv`.
- Do NOT use columns whose name contains `doman`.
- By default do NOT use family one-hot features in model selection, because
  Phase 2 may contain unseen RT families.

Main outputs
------------
- LOFO grid: model/hyperparameter comparison under leave-one-family-out.
- OOF predictions/submission-style CSV for the selected non-Doman tool.
- A final fitted model bundle for later Phase-2-style inference once new ESM2
  embeddings/features are produced.
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, normalize

from baseline_lofo import cls_score, weighted_spearman

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "phase2_non_doman_v3_tool"
V3_PRIOR = ROOT / "data" / "curated" / "external_prior_seed_v3.csv"
FORBIDDEN_TOKEN = "doman"
PHYLO_NAMES = {
    "dist_to_baseline",
    "dist_to_best_wildtype",
    "dist_to_retroviral",
    "mean_dist_to_all",
    "min_dist_to_any",
    "branch_length",
    "depth_from_root",
    "avg_conservation",
    "n_gaps",
    "gap_fraction",
}


@dataclass(frozen=True)
class Config:
    model: str = "knn"  # knn, ridge, rf, gbr
    pca_dim: int = 16
    k: int = 10
    teacher_weight: float = 0.65
    active_weight: float = 0.0
    use_phylo: bool = False
    use_v6_numeric: bool = False
    use_bigset: bool = False
    use_family: bool = False
    invert_score: bool = False


def norm01(x: Iterable[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0, posinf=0.0, neginf=0.0)
    lo = np.min(x)
    hi = np.max(x)
    if hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def rank01(x: Iterable[float]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0, posinf=0.0, neginf=0.0)
    return (rankdata(x, method="average") - 1) / max(1, len(x) - 1)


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


def safe_numeric_columns(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    cols: list[str] = []
    for col in df.columns:
        lc = col.lower()
        if col in exclude:
            continue
        if FORBIDDEN_TOKEN in lc:
            continue
        # Family one-hot from v6 is not Phase-2 deployable for unseen families.
        if lc.startswith("family_"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) and not df[col].isna().all():
            cols.append(col)
    return cols


def load_esm2(raw: pd.DataFrame) -> pd.DataFrame:
    z = np.load(ROOT / "data" / "raw" / "esm2_embeddings.npz", allow_pickle=True)
    emb = z["embeddings"].astype("float64")
    out = pd.DataFrame(emb, columns=[f"esm2_{i}" for i in range(emb.shape[1])])
    out["rt_name"] = z["names"].astype(str)
    return raw[["rt_name"]].merge(out, on="rt_name", how="left")


def load_bigset_similarity() -> pd.DataFrame:
    path = ROOT / "data" / "derived" / "rt_to_centroid_similarity.csv"
    if not path.exists():
        return pd.DataFrame(columns=["rt_name"])
    df = pd.read_csv(path)
    if "query" in df.columns:
        out = df.rename(columns={"query": "rt_name"}).copy()
    else:
        out = pd.read_csv(path, index_col=0)
        out["rt_name"] = out.index
        out = out.reset_index(drop=True)
    out = out.rename(columns={c: f"bigset_sim_{c}" for c in out.columns if c != "rt_name"})
    for c in out.columns:
        if c != "rt_name":
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def build_table() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    prior = pd.read_csv(V3_PRIOR)[["rt_name", "external_prior_score", "external_evidence_type", "external_rationale"]]
    if any(FORBIDDEN_TOKEN in str(x).lower() for x in prior["external_evidence_type"].fillna("")):
        raise RuntimeError("external_prior_seed_v3 appears contaminated with Doman evidence types")

    df = raw[["rt_name", "sequence", "rt_family", "active", "pe_efficiency_pct", "protein_length_aa"]].copy()
    df = df.merge(prior, on="rt_name", how="left")
    df["external_prior_score"] = df["external_prior_score"].fillna(0.12)

    feature_frames: list[pd.DataFrame] = []
    feature_cols: list[str] = []

    esm = load_esm2(raw)
    feature_frames.append(esm)
    feature_cols += [c for c in esm.columns if c.startswith("esm2_")]

    seq_feat = pd.DataFrame([sequence_features(s) for s in df["sequence"]])
    seq_feat.insert(0, "rt_name", df["rt_name"].values)
    feature_frames.append(seq_feat)
    feature_cols += [c for c in seq_feat.columns if c != "rt_name"]

    phylo_path = ROOT / "data" / "derived" / "phylogenetic_features.csv"
    if phylo_path.exists():
        phylo = pd.read_csv(phylo_path)
        keep = ["rt_name"] + safe_numeric_columns(phylo, {"rt_name"})
        phylo = phylo[keep]
        feature_frames.append(phylo)
        feature_cols += [c for c in phylo.columns if c != "rt_name"]

    v6_path = ROOT / "data" / "processed" / "feature_matrix_v6.csv"
    if v6_path.exists():
        v6 = pd.read_csv(v6_path)
        exclude = {"sequence", "active", "pe_efficiency_pct", "protein_length_aa"}
        v6_numeric = ["rt_name"] + safe_numeric_columns(v6, exclude)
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

    seen: set[str] = set()
    feature_cols = [c for c in feature_cols if not (c in seen or seen.add(c))]
    bad = [c for c in feature_cols if FORBIDDEN_TOKEN in c.lower()]
    if bad:
        raise RuntimeError(f"Doman leakage columns detected: {bad}")

    groups = {
        "esm2": sum(c.startswith("esm2_") for c in feature_cols),
        "seq_composition": sum(c.startswith("aa_") or c in {"seq_len_log", "has_yxdd"} for c in feature_cols),
        "phylo": sum(c in PHYLO_NAMES for c in feature_cols),
        "v6_numeric_non_doman_nonfamily": sum(c.startswith("v6_") for c in feature_cols),
        "bigset": sum(c.startswith("bigset_sim_") for c in feature_cols),
        "family_ablation_only": sum(c.startswith("family_") for c in feature_cols),
    }
    return df, feature_cols, groups


def select_cols(feature_cols: list[str], cfg: Config) -> list[str]:
    cols: list[str] = []
    for c in feature_cols:
        if c.startswith("family_") and not cfg.use_family:
            continue
        if c.startswith("bigset_sim_") and not cfg.use_bigset:
            continue
        if c.startswith("v6_") and not cfg.use_v6_numeric:
            continue
        if c in PHYLO_NAMES and not cfg.use_phylo:
            continue
        cols.append(c)
    return cols


def clean_matrix(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], SimpleImputer, StandardScaler]:
    Xtr_df = train[cols].replace([np.inf, -np.inf], np.nan)
    Xte_df = test[cols].replace([np.inf, -np.inf], np.nan)
    # Avoid fold-specific all-NaN columns causing imputer dimension changes.
    good_cols = [c for c in cols if not Xtr_df[c].isna().all()]
    Xtr_df = Xtr_df[good_cols]
    Xte_df = Xte_df[good_cols]
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(Xtr_df))
    Xte = sc.transform(imp.transform(Xte_df))
    Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
    return Xtr, Xte, good_cols, imp, sc


def pca_split(Xtr: np.ndarray, Xte: np.ndarray, pca_dim: int) -> tuple[np.ndarray, np.ndarray]:
    ncomp = max(1, min(pca_dim, Xtr.shape[0] - 1, Xtr.shape[1]))
    pca = PCA(n_components=ncomp, random_state=42, svd_solver="full")
    return pca.fit_transform(Xtr), pca.transform(Xte)


def make_reg(model: str) -> Pipeline:
    if model == "rf":
        est = RandomForestRegressor(n_estimators=220, min_samples_leaf=3, random_state=42)
    elif model == "gbr":
        est = GradientBoostingRegressor(n_estimators=120, max_depth=2, learning_rate=0.035, random_state=42)
    else:
        est = Ridge(alpha=8.0)
    return Pipeline([("reg", est)])


def make_clf() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced", random_state=42)


def blended_train_target(train: pd.DataFrame, cfg: Config) -> np.ndarray:
    teacher = rank01(train["external_prior_score"].fillna(0.12).to_numpy(float))
    eff = rank01(train["pe_efficiency_pct"].fillna(0).to_numpy(float))
    active = train["active"].to_numpy(float)
    w_eff = max(0.0, 1.0 - cfg.teacher_weight - cfg.active_weight)
    return w_eff * eff + cfg.teacher_weight * teacher + cfg.active_weight * active


def lofo_knn(df: pd.DataFrame, feature_cols: list[str], cfg: Config) -> np.ndarray:
    fam = df["rt_family"].astype(str).to_numpy()
    pred = np.zeros(len(df), dtype=float)
    cols = select_cols(feature_cols, cfg)
    for family in sorted(set(fam)):
        train = df[fam != family].copy()
        test = df[fam == family].copy()
        Xtr, Xte, _, _, _ = clean_matrix(train, test, cols)
        Xtr = normalize(Xtr)
        Xte = normalize(Xte)
        # Squared Euclidean on L2-normalized vectors is monotonic with cosine distance.
        dist = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
        kk = max(1, min(cfg.k, len(train)))
        idx = np.argsort(dist, axis=1)[:, :kk]
        dsel = np.take_along_axis(dist, idx, axis=1)
        weights = 1.0 / (dsel + 1e-3)
        weights = weights / weights.sum(axis=1, keepdims=True)
        y = blended_train_target(train, cfg)
        pred[fam == family] = (weights * y[idx]).sum(axis=1)
    pred = norm01(pred)
    return 1.0 - pred if cfg.invert_score else pred


def lofo_regression(df: pd.DataFrame, feature_cols: list[str], cfg: Config) -> np.ndarray:
    fam = df["rt_family"].astype(str).to_numpy()
    pred = np.zeros(len(df), dtype=float)
    cols = select_cols(feature_cols, cfg)
    for family in sorted(set(fam)):
        train = df[fam != family].copy()
        test = df[fam == family].copy()
        Xtr, Xte, _, _, _ = clean_matrix(train, test, cols)
        Xtr_p, Xte_p = pca_split(Xtr, Xte, cfg.pca_dim)

        y_eff = rank01(train["pe_efficiency_pct"].fillna(0).to_numpy(float))
        y_teacher = rank01(train["external_prior_score"].fillna(0.12).to_numpy(float))
        y_active = train["active"].to_numpy(int)

        eff_model = make_reg(cfg.model)
        teacher_model = make_reg(cfg.model)
        active_model = make_clf()
        eff_model.fit(Xtr_p, y_eff)
        teacher_model.fit(Xtr_p, y_teacher)
        active_model.fit(Xtr_p, y_active)

        eff_s = norm01(eff_model.predict(Xte_p))
        teacher_s = norm01(teacher_model.predict(Xte_p))
        active_s = active_model.predict_proba(Xte_p)[:, 1]
        w_eff = max(0.0, 1.0 - cfg.teacher_weight - cfg.active_weight)
        pred[fam == family] = w_eff * eff_s + cfg.teacher_weight * teacher_s + cfg.active_weight * active_s
    pred = norm01(pred)
    return 1.0 - pred if cfg.invert_score else pred


def lofo(df: pd.DataFrame, feature_cols: list[str], cfg: Config) -> np.ndarray:
    if cfg.model == "knn":
        return lofo_knn(df, feature_cols, cfg)
    return lofo_regression(df, feature_cols, cfg)


def score(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = df["active"].to_numpy(int)
    eff = df["pe_efficiency_pct"].fillna(0).to_numpy(float)
    pr = float(average_precision_score(y, pred))
    ws = float(weighted_spearman(pred, eff, y))
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": float(cls_score(pr, ws))}


def config_grid(quick: bool, include_family_ablation: bool) -> list[Config]:
    fam_opts = [False, True] if include_family_ablation else [False]
    if quick:
        return [
            Config(model="knn", k=10, teacher_weight=0.0, active_weight=0.0, use_phylo=False, use_v6_numeric=False, use_bigset=False, use_family=False),
            Config(model="knn", k=10, teacher_weight=0.65, active_weight=0.0, use_phylo=False, use_v6_numeric=False, use_bigset=False, use_family=False),
            Config(model="ridge", pca_dim=16, teacher_weight=0.35, active_weight=0.25, use_phylo=True, use_v6_numeric=True, use_bigset=False, use_family=False),
        ]
    configs: list[Config] = []
    # KNN label propagation is the core Phase-2 deployable route.
    for k in [3, 5, 10, 20, 40]:
        for tw, aw in [(0.0, 0.0), (0.35, 0.0), (0.65, 0.0), (0.5, 0.25), (0.35, 0.35)]:
            for use_phylo in [False, True]:
                for use_v6 in [False, True]:
                    for use_bigset in [False, True]:
                        for use_family in fam_opts:
                            configs.append(Config("knn", 16, k, tw, aw, use_phylo, use_v6, use_bigset, use_family, False))
                            configs.append(Config("knn", 16, k, tw, aw, use_phylo, use_v6, use_bigset, use_family, True))
    # A smaller supervised distillation grid as an ablation.
    for pca in [8, 16, 32]:
        for tw, aw in [(0.0, 0.0), (0.35, 0.0), (0.35, 0.25), (0.5, 0.25)]:
            for model in ["ridge", "rf", "gbr"]:
                for use_phylo in [False, True]:
                    for use_v6 in [False, True]:
                        for use_bigset in [False, True]:
                            for use_family in fam_opts:
                                configs.append(Config(model, pca, 10, tw, aw, use_phylo, use_v6, use_bigset, use_family, False))
                                configs.append(Config(model, pca, 10, tw, aw, use_phylo, use_v6, use_bigset, use_family, True))
    return configs


def fit_final_bundle(df: pd.DataFrame, feature_cols: list[str], cfg_dict: dict, out_dir: Path) -> None:
    cfg = Config(**{k: cfg_dict[k] for k in Config.__dataclass_fields__})
    cols = select_cols(feature_cols, cfg)
    X_df = df[cols].replace([np.inf, -np.inf], np.nan)
    good_cols = [c for c in cols if not X_df[c].isna().all()]
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X = sc.fit_transform(imp.fit_transform(X_df[good_cols]))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    bundle = {
        "config": cfg_dict,
        "feature_cols": good_cols,
        "imputer": imp,
        "scaler": sc,
        "reference_rt_name": df["rt_name"].tolist(),
        "reference_rt_family": df["rt_family"].tolist(),
        "leakage_rule": "pre-Doman v3 teacher only; no column/file containing 'doman'; family disabled unless explicit ablation",
    }
    if cfg.model == "knn":
        bundle["model_type"] = "knn_label_propagation"
        bundle["reference_X_normalized"] = normalize(X)
        bundle["reference_target"] = blended_train_target(df, cfg)
    else:
        Xp, _ = pca_split(X, X, cfg.pca_dim)
        target = blended_train_target(df, cfg)
        model = make_reg(cfg.model)
        model.fit(Xp, target)
        bundle["model_type"] = "supervised_student"
        bundle["pca"] = PCA(n_components=Xp.shape[1], random_state=42, svd_solver="full").fit(X)
        bundle["student_model"] = model
    joblib.dump(bundle, out_dir / "non_doman_phase2_model_bundle.joblib")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--include-family-ablation", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols, groups = build_table()
    configs = config_grid(args.quick, args.include_family_ablation)
    rows: list[dict] = []
    best: dict | None = None
    best_pred: np.ndarray | None = None
    for i, cfg in enumerate(configs, start=1):
        pred = lofo(df, feature_cols, cfg)
        m = score(df, pred)
        row = {**asdict(cfg), **m, "n_features_selected": len(select_cols(feature_cols, cfg))}
        rows.append(row)
        if best is None or row["cls"] > best["cls"]:
            best = row
            best_pred = pred
            print(f"[BEST {i}/{len(configs)}] {row}", flush=True)

    assert best is not None and best_pred is not None
    grid = pd.DataFrame(rows).sort_values("cls", ascending=False)
    grid.to_csv(args.output_dir / "non_doman_v3_tool_grid.csv", index=False)

    out = df[["rt_name", "rt_family", "active", "pe_efficiency_pct", "external_prior_score", "external_evidence_type", "external_rationale"]].copy()
    out["non_doman_phase2_score"] = best_pred
    out.to_csv(args.output_dir / "oof_predictions_non_doman_v3_tool.csv", index=False)
    out[["rt_name", "non_doman_phase2_score"]].rename(columns={"non_doman_phase2_score": "predicted_score"}).to_csv(args.output_dir / "kaggle_submission_oof_style.csv", index=False)

    fit_final_bundle(df, feature_cols, best, args.output_dir)

    meta = {
        "purpose": "Phase2-deployable non-Doman student/propagation tool distilled from external_prior_seed_v3 plus sequence/phylo/v6/bigset features",
        "teacher": str(V3_PRIOR.relative_to(ROOT)),
        "explicitly_excludes": "Doman files/columns; v4/v5 Doman priors are not used",
        "family_features_in_selected_model": bool(best["use_family"]),
        "feature_group_counts": groups,
        "best": best,
        "top20": grid.head(20).to_dict(orient="records"),
    }
    (args.output_dir / "best_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    report = [
        "# Phase 2 non-Doman v3 prior tool\n\n",
        "This is the pre-Doman external-prior route for Phase 2: `external_prior_seed_v3.csv` is used only as a teacher/reference signal, while the selected model uses deployable sequence-derived features. Doman v4/v5 evidence is explicitly excluded.\n\n",
        "## Leakage rule\n\n",
        "- no file/column containing `doman` is used;\n- family one-hot is disabled by default and only appears if `--include-family-ablation` is set;\n- selected model family feature usage: `",
        str(bool(best["use_family"])),
        "`.\n\n",
        "## Feature groups available\n\n",
        pd.DataFrame([groups]).to_markdown(index=False),
        "\n\n## Best LOFO config\n\n",
        pd.DataFrame([best]).to_markdown(index=False),
        "\n\n## Top 25 LOFO configs\n\n",
        grid.head(25).to_markdown(index=False),
        "\n\n## OOF predictions sorted by non-Doman Phase2 score\n\n",
        out.sort_values("non_doman_phase2_score", ascending=False).to_markdown(index=False),
        "\n\n## Artifacts\n\n",
        "- `non_doman_v3_tool_grid.csv`\n- `oof_predictions_non_doman_v3_tool.csv`\n- `kaggle_submission_oof_style.csv`\n- `non_doman_phase2_model_bundle.joblib`\n",
    ]
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")
    print("BEST", best)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
