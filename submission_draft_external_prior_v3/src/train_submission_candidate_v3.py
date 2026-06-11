#!/usr/bin/env python3
"""Train submission candidate v3.

Candidate v3 keeps the strong v2 handcrafted LOFO candidate and adds two small,
strict-LOFO sequence priors:

1. ESM2 PCA4 logistic activity prior (helps PR-AUC / active separation).
2. Amino-acid composition logistic prior (small rank calibration boost).

Important caveat: blend weights were selected on the same 57-sample local OOF
set, so this is a public/local-score candidate, not an unbiased estimate of
future generalization.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, detect_columns, normalize_label, weighted_spearman

AA = "ACDEFGHIKLMNPQRSTVWY"


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def rank01(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average", pct=True).to_numpy(dtype=float)


def aa_comp(seqs: list[str]) -> pd.DataFrame:
    rows = []
    for s in seqs:
        s = str(s)
        n = max(1, len(s))
        row = {f"aa_{a}": s.count(a) / n for a in AA}
        row.update(
            {
                "seq_len": len(s),
                "frac_pos": sum(s.count(a) for a in "KRH") / n,
                "frac_neg": sum(s.count(a) for a in "DE") / n,
                "frac_aromatic": sum(s.count(a) for a in "FWY") / n,
                "frac_hydrophobic": sum(s.count(a) for a in "AILMFWV") / n,
                "frac_polar": sum(s.count(a) for a in "STNQCY") / n,
                "yxdd_pos_frac": (s.find("Y") / n) if "Y" in s else -1,
                "has_yxdd_like": int(any(m in s for m in ["YVDD", "YIDD", "YLDD", "YMDD", "YADD", "YFDD", "YCDD", "YSDD", "YTDD"])),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def load_esm2(data_dir: Path, names: pd.Series) -> np.ndarray:
    z = np.load(data_dir / "esm2_embeddings.npz", allow_pickle=True)
    emb_names = [str(x) for x in z["names"]]
    emb = np.asarray(z["embeddings"], dtype=np.float64)
    lookup = {name: i for i, name in enumerate(emb_names)}
    return emb[[lookup[str(name)] for name in names]]


def lofo_esm2_pca4_logreg(emb: np.ndarray, y: np.ndarray, families: pd.Series) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for family in sorted(families.unique()):
        test = (families == family).to_numpy()
        train = ~test
        n_components = max(1, min(4, train.sum() - 1, emb.shape[1]))
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=n_components, svd_solver="full", random_state=42)),
                ("clf", LogisticRegression(C=0.02, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
            ]
        )
        pipe.fit(emb[train], y[train])
        oof[test] = pipe.predict_proba(emb[test])[:, 1]
    return oof


def lofo_aacomp_logreg(comp: pd.DataFrame, y: np.ndarray, families: pd.Series) -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for family in sorted(families.unique()):
        test = (families == family).to_numpy()
        train = ~test
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
            ]
        )
        pipe.fit(comp.loc[train], y[train])
        oof[test] = pipe.predict_proba(comp.loc[test])[:, 1]
    return oof


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(float(y_score.min()), float(y_score.max()), 201):
        f1 = float(f1_score(y_true, (y_score >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--v2-oof", type=Path, default=Path("outputs/submission_candidate_v2/oof_predictions.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/submission_candidate_v3"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_dir / "rt_sequences.csv")
    cols = detect_columns(df)
    df[cols.label_col] = normalize_label(df[cols.label_col])
    y = df[cols.label_col].to_numpy(dtype=int)
    eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    families = df[cols.family_col].astype(str)

    v2 = pd.read_csv(args.v2_oof)
    v2_score = v2["predicted_score"].to_numpy(dtype=float)

    esm2_prior = lofo_esm2_pca4_logreg(load_esm2(args.data_dir, df[cols.name_col]), y, families)
    v3_esm2_blend = 0.64 * rank01(v2_score) + 0.36 * normalize01(esm2_prior)

    comp_prior = lofo_aacomp_logreg(aa_comp(df["sequence"].astype(str).to_list()), y, families)
    final_score = 0.82 * rank01(v3_esm2_blend) + 0.18 * normalize01(comp_prior)

    pr = float(average_precision_score(y, final_score))
    ws = weighted_spearman(final_score, eff, y)
    cls = cls_score(pr, ws)
    threshold, best_f1 = choose_threshold(y, final_score)

    out = df[[cols.name_col, cols.family_col, cols.label_col, cols.efficiency_col]].copy()
    out = out.rename(columns={cols.name_col: "rt_name", cols.family_col: "rt_family", cols.label_col: "active", cols.efficiency_col: "pe_efficiency_pct"})
    out["v2_score"] = v2_score
    out["esm2_pca4_logreg_prior"] = esm2_prior
    out["v3_esm2_blend_score"] = v3_esm2_blend
    out["aacomp_logreg_prior"] = comp_prior
    out["predicted_active"] = (final_score >= threshold).astype(int)
    out["predicted_score"] = final_score

    prediction_cols = ["rt_name", "predicted_active", "predicted_score"]
    kaggle_cols = ["rt_name", "predicted_score"]
    out.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    out[prediction_cols].to_csv(args.output_dir / "predictions.csv", index=False)
    out[kaggle_cols].to_csv(args.output_dir / "kaggle_submission.csv", index=False)

    metrics = {
        "candidate": "v3_esm2_pca4_plus_aacomp_blend",
        "formula": "0.82*rank(0.64*rank(v2_score)+0.36*normalize(esm2_pca4_logreg_C0.02)) + 0.18*normalize(aacomp_logreg_C1)",
        "pr_auc": pr,
        "weighted_spearman": ws,
        "cls": cls,
        "best_f1_threshold": threshold,
        "best_f1": best_f1,
        "n": int(len(y)),
        "n_active": int(y.sum()),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
