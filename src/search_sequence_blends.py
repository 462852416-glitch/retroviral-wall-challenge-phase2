#!/usr/bin/env python3
"""Search sequence-composition/k-mer priors and blends with the v3 ESM2 blend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

from baseline_lofo import cls_score, detect_columns, normalize_label, weighted_spearman

AA = "ACDEFGHIKLMNPQRSTVWY"


def normalize01(x):
    x = np.asarray(x, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if hi <= lo else (x - lo) / (hi - lo)


def rank01(x):
    return pd.Series(x).rank(method="average", pct=True).to_numpy(float)


def score(y, eff, pred):
    pr = float(average_precision_score(y, pred))
    ws = weighted_spearman(pred, eff, y)
    return pr, ws, cls_score(pr, ws)


def aa_comp(seqs):
    rows = []
    for s in seqs:
        s = str(s)
        n = max(1, len(s))
        row = {f"aa_{a}": s.count(a) / n for a in AA}
        row.update({
            "seq_len": len(s),
            "frac_pos": sum(s.count(a) for a in "KRH") / n,
            "frac_neg": sum(s.count(a) for a in "DE") / n,
            "frac_aromatic": sum(s.count(a) for a in "FWY") / n,
            "frac_hydrophobic": sum(s.count(a) for a in "AILMFWV") / n,
            "frac_polar": sum(s.count(a) for a in "STNQCY") / n,
            "yxdd_pos_frac": (s.find("Y") / n) if "Y" in s else -1,
            "has_yxdd_like": int(any(m in s for m in ["YVDD", "YIDD", "YLDD", "YMDD", "YADD", "YFDD", "YCDD", "YSDD", "YTDD"])),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    out_dir = Path("outputs/sequence_blend_search")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/raw/rt_sequences.csv")
    cols = detect_columns(df)
    df[cols.label_col] = normalize_label(df[cols.label_col])
    y = df[cols.label_col].to_numpy(int)
    eff = df[cols.efficiency_col].fillna(0).to_numpy(float)
    fam = df[cols.family_col].astype(str)
    seqs = df["sequence"].astype(str).to_list()
    comp = aa_comp(seqs)

    base = pd.read_csv("outputs/submission_candidate_v2/oof_predictions.csv")
    v2_score = base["predicted_score"].to_numpy(float)
    esm_v3 = pd.read_csv("outputs/esm2_blend_search/oof_predictions.csv")["predicted_score"].to_numpy(float)

    preds = {"v2_score": v2_score, "esm2_v3_blend": esm_v3}

    # Composition models.
    for c in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
        oof = np.zeros(len(df))
        for f in sorted(fam.unique()):
            test = (fam == f).to_numpy(); train = ~test
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
            ])
            pipe.fit(comp.loc[train], y[train])
            oof[test] = pipe.predict_proba(comp.loc[test])[:, 1]
        preds[f"aacomp_logreg_C{c:g}"] = oof

    # Character k-mer SVD models.
    for ngram in [(2, 2), (3, 3), (2, 3)]:
        for dim in [4, 8, 12, 16, 24, 32]:
            for c in [0.02, 0.05, 0.1, 0.2, 0.5]:
                oof = np.zeros(len(df))
                for f in sorted(fam.unique()):
                    test = (fam == f).to_numpy(); train = ~test
                    vec = CountVectorizer(analyzer="char", ngram_range=ngram, lowercase=False, min_df=1)
                    xtr = vec.fit_transform([seqs[i] for i in np.flatnonzero(train)])
                    xte = vec.transform([seqs[i] for i in np.flatnonzero(test)])
                    ncomp = max(1, min(dim, xtr.shape[0] - 1, xtr.shape[1] - 1))
                    pipe = Pipeline([
                        ("scale", MaxAbsScaler()),
                        ("svd", TruncatedSVD(n_components=ncomp, random_state=42)),
                        ("std", StandardScaler()),
                        ("clf", LogisticRegression(C=c, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
                    ])
                    pipe.fit(xtr, y[train])
                    oof[test] = pipe.predict_proba(xte)[:, 1]
                preds[f"kmer{ngram[0]}{ngram[1]}_svd{dim}_logreg_C{c:g}"] = oof

    rows = []
    for name, pred in preds.items():
        pr, ws, cls = score(y, eff, pred)
        rows.append({"candidate": name, "terms": name, "pr_auc": pr, "weighted_spearman": ws, "cls": cls})

    weights = np.linspace(0, 1, 101)
    # Blend each sequence prior into current best v3.
    for name, pred in preds.items():
        if name in ["v2_score", "esm2_v3_blend"]:
            continue
        for mode in ["raw", "rank"]:
            a = rank01(esm_v3)
            b = rank01(pred) if mode == "rank" else normalize01(pred)
            for w in weights:
                blend = w * a + (1 - w) * b
                pr, ws, cls = score(y, eff, blend)
                rows.append({"candidate": f"blend_v3_{name}_{mode}_w{w:.2f}", "terms": f"{w:.2f}*v3_rank+{1-w:.2f}*{name}_{mode}", "pr_auc": pr, "weighted_spearman": ws, "cls": cls})

    res = pd.DataFrame(rows).sort_values(["cls", "pr_auc", "weighted_spearman"], ascending=False)
    res.to_csv(out_dir / "search_results.csv", index=False)
    best = res.iloc[0].to_dict()
    print(res.head(30).to_string(index=False))
    print("BEST", json.dumps(best, indent=2))
    (out_dir / "best_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
