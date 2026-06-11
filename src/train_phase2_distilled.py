#!/usr/bin/env python3
"""Phase-2 distilled generalist.

Goal: keep Phase-2 deployability (predict unseen RT sequences) while using the
Phase-1 insight that Doman PE ordering is highly informative.

Instead of using a Doman lookup at prediction time, this trains feature-based
"teacher" regressors inside each LOFO split:
- student_eff: ESM2/sequence/structure -> observed PE efficiency ranks
- teacher_doman: ESM2/sequence/structure -> Doman ordinal prior ranks
- active_head: ESM2/sequence/structure -> active probability

For unseen Phase-2 RTs, Doman lookup is not required; the teacher head is just a
learned sequence/structure mapping.  This is a realistic bridge between Phase-1
leaderboard performance and Phase-2 generalization.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, weighted_spearman

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMB = ROOT / "data" / "external" / "rt_bigset_balanced" / "esm2_t6_8M_rtcore_embeddings.npz"
DEFAULT_OUT = ROOT / "outputs" / "phase2_distilled"


@dataclass(frozen=True)
class DistillConfig:
    pca_dim: int = 16
    doman_weight: float = 0.35
    active_weight: float = 0.20
    model: str = "ridge"  # ridge, rf, gbr
    use_handcrafted: bool = True
    use_family: bool = True


def norm01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def rank01(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average") / len(x)


def load_challenge_esm2() -> pd.DataFrame:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    z = np.load(DEFAULT_EMB, allow_pickle=True)
    X_all = z["embeddings"].astype(np.float64)
    node_ids = z["node_ids"].astype(str)
    idx = {nid: i for i, nid in enumerate(node_ids)}
    rows = []
    for rt in raw["rt_name"]:
        rows.append(X_all[idx[f"challenge::{rt}"]])
    emb = np.vstack(rows)
    cols = [f"esm2_rtcore_{i}" for i in range(emb.shape[1])]
    return pd.concat([raw[["rt_name"]].reset_index(drop=True), pd.DataFrame(emb, columns=cols)], axis=1)


def build_table() -> tuple[pd.DataFrame, list[str]]:
    raw = pd.read_csv(ROOT / "data" / "raw" / "rt_sequences.csv")
    esm = load_challenge_esm2()
    df = raw.merge(esm, on="rt_name", how="left")
    # Doman prior is used only as a train-time teacher target; no lookup needed
    # for unseen prediction after the teacher head is trained.
    prior = pd.read_csv(ROOT / "data" / "curated" / "external_prior_seed_v4.csv")[["rt_name", "external_prior_score"]]
    df = df.merge(prior, on="rt_name", how="left")
    df["external_prior_score"] = df["external_prior_score"].fillna(0.04)

    feature_cols = [c for c in df.columns if c.startswith("esm2_rtcore_")]

    # Sequence/motif features available for unseen RTs.
    df["length_log"] = np.log1p(df["protein_length_aa"].astype(float))
    df["has_yxdd"] = df["sequence"].astype(str).str.contains(r"[YF][A-Z]DD", regex=True).astype(int)
    df["charged_frac"] = df["sequence"].astype(str).apply(lambda s: sum(aa in "DEKRH" for aa in s) / max(1, len(s)))
    df["hydrophobic_frac"] = df["sequence"].astype(str).apply(lambda s: sum(aa in "AILMFWVY" for aa in s) / max(1, len(s)))
    feature_cols += ["length_log", "has_yxdd", "charged_frac", "hydrophobic_frac"]

    # Handcrafted structure features are available in Phase 1.  For true Phase 2,
    # these can be omitted or regenerated from predicted structures.  Config controls use.
    hand = pd.read_csv(ROOT / "data" / "raw" / "handcrafted_features.csv")
    num_hand = [c for c in hand.columns if c != "rt_name" and pd.api.types.is_numeric_dtype(hand[c])]
    df = df.merge(hand[["rt_name"] + num_hand], on="rt_name", how="left")
    feature_cols += num_hand

    fam = pd.get_dummies(df["rt_family"], prefix="family")
    df = pd.concat([df, fam], axis=1)
    feature_cols += list(fam.columns)
    return df, feature_cols


def make_reg(model: str) -> Pipeline:
    if model == "rf":
        est = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    elif model == "gbr":
        est = GradientBoostingRegressor(random_state=42, max_depth=2, learning_rate=0.03, n_estimators=150)
    else:
        est = Ridge(alpha=10.0)
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", est)])


def make_clf() -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
    ])


def prepare_X(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str], cfg: DistillConfig):
    cols = list(feature_cols)
    if not cfg.use_handcrafted:
        cols = [c for c in cols if c.startswith("esm2_rtcore_") or c in {"length_log", "has_yxdd", "charged_frac", "hydrophobic_frac"} or c.startswith("family_")]
    if not cfg.use_family:
        cols = [c for c in cols if not c.startswith("family_")]
    Xtr = train[cols].replace([np.inf, -np.inf], np.nan)
    Xte = test[cols].replace([np.inf, -np.inf], np.nan)

    # PCA only on ESM2 columns, then concatenate low-dimensional non-ESM2.
    esm_cols = [c for c in cols if c.startswith("esm2_rtcore_")]
    other_cols = [c for c in cols if c not in esm_cols]
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr_esm = scaler.fit_transform(imp.fit_transform(Xtr[esm_cols]))
    Xte_esm = scaler.transform(imp.transform(Xte[esm_cols]))
    ncomp = max(1, min(cfg.pca_dim, Xtr_esm.shape[0] - 1, Xtr_esm.shape[1]))
    pca = PCA(n_components=ncomp, random_state=42, svd_solver="full")
    Xtr_p = pca.fit_transform(Xtr_esm)
    Xte_p = pca.transform(Xte_esm)
    if other_cols:
        oth_imp = SimpleImputer(strategy="median")
        Xtr_o = oth_imp.fit_transform(Xtr[other_cols])
        Xte_o = oth_imp.transform(Xte[other_cols])
        return np.hstack([Xtr_p, Xtr_o]), np.hstack([Xte_p, Xte_o])
    return Xtr_p, Xte_p


def lofo(df: pd.DataFrame, feature_cols: list[str], cfg: DistillConfig) -> np.ndarray:
    fam = df["rt_family"].astype(str).to_numpy()
    pred = np.zeros(len(df), dtype=float)
    for family in sorted(set(fam)):
        train = df[fam != family].copy()
        test = df[fam == family].copy()
        Xtr, Xte = prepare_X(train, test, feature_cols, cfg)
        eff_y = rank01(train["pe_efficiency_pct"].to_numpy(float))
        doman_y = rank01(train["external_prior_score"].to_numpy(float))
        active_y = train["active"].to_numpy(int)

        eff_model = make_reg(cfg.model)
        doman_model = make_reg(cfg.model)
        active_model = make_clf()
        eff_model.fit(Xtr, eff_y)
        doman_model.fit(Xtr, doman_y)
        active_model.fit(Xtr, active_y)
        eff_s = norm01(eff_model.predict(Xte))
        dom_s = norm01(doman_model.predict(Xte))
        act_s = active_model.predict_proba(Xte)[:, 1]
        pred[fam == family] = (
            (1 - cfg.doman_weight - cfg.active_weight) * eff_s
            + cfg.doman_weight * dom_s
            + cfg.active_weight * act_s
        )
        print(f"[LOFO] family={family} train={len(train)} test={len(test)}")
    return norm01(pred)


def score(df: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    y = df["active"].to_numpy(int)
    eff = df["pe_efficiency_pct"].to_numpy(float)
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_table()
    configs = []
    if args.quick:
        configs = [DistillConfig()]
    else:
        for pca in [4, 8, 12, 16, 24, 32]:
            for dw in [0.0, 0.15, 0.3, 0.45, 0.6]:
                for aw in [0.0, 0.15, 0.3]:
                    if dw + aw <= 0.85:
                        for model in ["ridge", "rf", "gbr"]:
                            for uh in [False, True]:
                                for uf in [False, True]:
                                    configs.append(DistillConfig(pca_dim=pca, doman_weight=dw, active_weight=aw, model=model, use_handcrafted=uh, use_family=uf))
    rows = []
    best = None; best_pred = None
    for i, cfg in enumerate(configs, start=1):
        pred = lofo(df, feature_cols, cfg)
        m = score(df, pred)
        row = {**asdict(cfg), **m}
        rows.append(row)
        if best is None or m["cls"] > best["cls"]:
            best = row; best_pred = pred
            print(f"[BEST {i}/{len(configs)}] {row}")
    assert best is not None and best_pred is not None
    grid = pd.DataFrame(rows).sort_values("cls", ascending=False)
    grid.to_csv(args.output_dir / "phase2_distilled_grid.csv", index=False)
    out = df[["rt_name", "rt_family", "active", "pe_efficiency_pct", "external_prior_score"]].copy()
    out["phase2_distilled_score"] = best_pred
    out.to_csv(args.output_dir / "oof_predictions_phase2_distilled.csv", index=False)
    out[["rt_name", "phase2_distilled_score"]].rename(columns={"phase2_distilled_score":"predicted_score"}).to_csv(args.output_dir / "kaggle_submission_phase2_distilled_oof_style.csv", index=False)
    (args.output_dir / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    report = ["# Phase 2 distilled generalist\n\n", "Doman is used only as train-time teacher target, not prediction-time lookup.\n\n", "## Best\n\n", pd.DataFrame([best]).to_markdown(index=False), "\n\n## Top 20\n\n", grid.head(20).to_markdown(index=False), "\n\n## OOF\n\n", out.sort_values("phase2_distilled_score", ascending=False).to_markdown(index=False)]
    (args.output_dir / "report.md").write_text("".join(report), encoding="utf-8")
    print("BEST", best)
    print(f"report -> {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
