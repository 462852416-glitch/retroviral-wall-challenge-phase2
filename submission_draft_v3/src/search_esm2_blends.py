#!/usr/bin/env python3
"""Search blends between v2 handcrafted candidate and ESM2 PCA activity priors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from baseline_lofo import cls_score, detect_columns, normalize_label, weighted_spearman


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def rank01(x: np.ndarray) -> np.ndarray:
    s = pd.Series(x)
    return s.rank(method="average", pct=True).to_numpy(dtype=float)


def load_base(data_dir: Path):
    rt_df = pd.read_csv(data_dir / "rt_sequences.csv")
    cols = detect_columns(rt_df)
    rt_df[cols.label_col] = normalize_label(rt_df[cols.label_col])
    return rt_df, cols


def load_esm2(data_dir: Path, names):
    z = np.load(data_dir / "esm2_embeddings.npz", allow_pickle=True)
    emb_names = [str(x) for x in z["names"]]
    emb = np.asarray(z["embeddings"], dtype=np.float64)
    lookup = {n: i for i, n in enumerate(emb_names)}
    return emb[[lookup[str(n)] for n in names]]


def score(y, eff, pred):
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return pr, ws, cls_score(pr, ws)


def main():
    data_dir = Path("data/raw")
    out_dir = Path("outputs/esm2_blend_search")
    out_dir.mkdir(parents=True, exist_ok=True)
    df, cols = load_base(data_dir)
    emb = load_esm2(data_dir, df[cols.name_col])
    y = df[cols.label_col].to_numpy(dtype=int)
    eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    families = df[cols.family_col].astype(str)

    v2 = pd.read_csv("outputs/submission_candidate_v2/oof_predictions.csv")
    base_score = v2["predicted_score"].to_numpy(float)
    base_clf = v2["clf_oof"].to_numpy(float)
    base_reg = normalize01(v2["reg_oof"].to_numpy(float))

    preds = {
        "v2_score": base_score,
        "v2_clf": base_clf,
        "v2_reg": base_reg,
    }

    dims = [2, 4, 6, 8, 12, 16, 24, 32, 40]
    cs = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    for dim in dims:
        for c in cs:
            key = f"esm2_pca{dim}_logreg_C{c:g}"
            oof = np.zeros(len(df), dtype=float)
            for fam in sorted(families.unique()):
                test = (families == fam).to_numpy()
                train = ~test
                n_comp = max(1, min(dim, train.sum() - 1, emb.shape[1]))
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=n_comp, svd_solver="full", random_state=42)),
                    ("clf", LogisticRegression(C=c, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
                ])
                pipe.fit(emb[train], y[train])
                oof[test] = pipe.predict_proba(emb[test])[:, 1]
            preds[key] = oof

    for dim in dims:
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            key = f"esm2_pca{dim}_ridge_a{alpha:g}"
            oof = np.zeros(len(df), dtype=float)
            for fam in sorted(families.unique()):
                test = (families == fam).to_numpy()
                train = ~test
                n_comp = max(1, min(dim, train.sum() - 1, emb.shape[1]))
                pipe = Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=n_comp, svd_solver="full", random_state=42)),
                    ("reg", Ridge(alpha=alpha)),
                ])
                pipe.fit(emb[train], eff[train])
                oof[test] = normalize01(pipe.predict(emb[test]))
            preds[key] = oof

    rows = []
    for name, pred in preds.items():
        pr, ws, cls = score(y, eff, pred)
        rows.append({"candidate": name, "terms": name, "pr_auc": pr, "weighted_spearman": ws, "cls": cls})

    # two-way blend: v2_score with every ESM2 prior, using both raw and rank-normalized terms
    weights = np.linspace(0, 1, 101)
    transforms = {"raw": lambda z: normalize01(z), "rank": rank01}
    for name, pred in preds.items():
        if name.startswith("v2"):
            continue
        for tbase_name, tbase in transforms.items():
            for tpred_name, tpred in transforms.items():
                a = tbase(base_score)
                b = tpred(pred)
                for w in weights:
                    blend = w * a + (1 - w) * b
                    pr, ws, cls = score(y, eff, blend)
                    rows.append({
                        "candidate": f"blend_v2_{name}_{tbase_name}_{tpred_name}_w{w:.2f}",
                        "terms": f"{w:.2f}*v2_score_{tbase_name}+{1-w:.2f}*{name}_{tpred_name}",
                        "pr_auc": pr,
                        "weighted_spearman": ws,
                        "cls": cls,
                    })

    # three-way blend among v2 classifier, v2 regressor, and selected top ESM2 candidates from single scores.
    single = pd.DataFrame(rows[:len(preds)]).sort_values("pr_auc", ascending=False)
    top_esm = [x for x in single["candidate"].head(12) if x.startswith("esm2")]
    grid = np.linspace(0, 1, 41)
    for name in top_esm:
        e = rank01(preds[name])
        c = rank01(base_clf)
        r = rank01(base_reg)
        for wc in grid:
            for wr in grid:
                if wc + wr > 1:
                    continue
                we = 1 - wc - wr
                blend = wc * c + wr * r + we * e
                pr, ws, cls = score(y, eff, blend)
                rows.append({
                    "candidate": f"tri_{name}_wc{wc:.3f}_wr{wr:.3f}_we{we:.3f}",
                    "terms": f"{wc:.3f}*v2_clf_rank+{wr:.3f}*v2_reg_rank+{we:.3f}*{name}_rank",
                    "pr_auc": pr,
                    "weighted_spearman": ws,
                    "cls": cls,
                })

    res = pd.DataFrame(rows).sort_values(["cls", "pr_auc", "weighted_spearman"], ascending=False)
    res.to_csv(out_dir / "search_results.csv", index=False)
    best = res.iloc[0].to_dict()
    print(res.head(30).to_string(index=False))
    print("BEST", json.dumps(best, indent=2))

    # save best oof/submission
    cand = str(best["candidate"])
    if cand.startswith("blend_v2_"):
        # reconstruct by parsing terms instead of brittle candidate string
        terms = str(best["terms"])
        # find the esm name between '*v2_score_' and second term; easier brute-force match candidate prefix
        best_pred = None
        for name, pred in preds.items():
            if name.startswith("esm2") and name in cand:
                for tbase_name, tbase in transforms.items():
                    for tpred_name, tpred in transforms.items():
                        for w in weights:
                            test_cand = f"blend_v2_{name}_{tbase_name}_{tpred_name}_w{w:.2f}"
                            if test_cand == cand:
                                best_pred = w * tbase(base_score) + (1 - w) * tpred(pred)
                                break
                        if best_pred is not None: break
                    if best_pred is not None: break
            if best_pred is not None: break
    elif cand.startswith("tri_"):
        # select matching row by recomputation
        best_pred = None
        for name in top_esm:
            if name in cand:
                e = rank01(preds[name]); c = rank01(base_clf); r = rank01(base_reg)
                for wc in grid:
                    for wr in grid:
                        if wc + wr > 1: continue
                        we = 1 - wc - wr
                        test_cand = f"tri_{name}_wc{wc:.3f}_wr{wr:.3f}_we{we:.3f}"
                        if test_cand == cand:
                            best_pred = wc*c + wr*r + we*e
                            break
                    if best_pred is not None: break
            if best_pred is not None: break
    else:
        best_pred = preds[cand]
    assert best_pred is not None
    out = df[[cols.name_col, cols.family_col, cols.label_col, cols.efficiency_col]].copy()
    out["predicted_score"] = best_pred
    out["predicted_active"] = (best_pred >= np.quantile(best_pred, 1 - y.mean())).astype(int)
    out.to_csv(out_dir / "oof_predictions.csv", index=False)
    out[[cols.name_col, "predicted_active", "predicted_score"]].rename(columns={cols.name_col: "rt_name"}).to_csv(out_dir / "predictions.csv", index=False)
    out[[cols.name_col, "predicted_score"]].rename(columns={cols.name_col: "rt_name"}).to_csv(out_dir / "kaggle_submission.csv", index=False)
    Path(out_dir / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
