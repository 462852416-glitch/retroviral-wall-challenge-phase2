#!/usr/bin/env python3
"""Benchmark handcrafted vs ESM2 vs fusion under LOFO."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from baseline_lofo import cls_score, detect_columns, normalize_label, weighted_spearman


def load_base(data_dir: Path):
    rt_df = pd.read_csv(data_dir / "rt_sequences.csv")
    feat_df = pd.read_csv(data_dir / "handcrafted_features.csv")
    cols = detect_columns(rt_df)
    feat_name_col = "rt_name"
    merged = rt_df.merge(feat_df, left_on=cols.name_col, right_on=feat_name_col, how="inner", suffixes=("", "_feat"))
    merged[cols.label_col] = normalize_label(merged[cols.label_col])

    exclude = {cols.name_col, cols.family_col, cols.label_col, feat_name_col}
    if cols.efficiency_col:
        exclude.add(cols.efficiency_col)
    handcrafted_cols = [c for c in merged.columns if c not in exclude and pd.api.types.is_numeric_dtype(merged[c])]
    return merged, cols, handcrafted_cols


def load_esm2(data_dir: Path) -> pd.DataFrame:
    z = np.load(data_dir / "esm2_embeddings.npz", allow_pickle=True)
    names = z["names"]
    emb = np.asarray(z["embeddings"], dtype=np.float64)
    cols = [f"esm2_{i}" for i in range(emb.shape[1])]
    out = pd.DataFrame(emb, columns=cols)
    out.insert(0, "rt_name", names)
    return out


def make_pipeline(mode: str, n_components: int | None = None) -> Pipeline:
    base_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if n_components is not None:
        base_steps.append(("pca", PCA(n_components=n_components, svd_solver="full", random_state=42)))
    base_steps.append(
        ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42))
    )
    return Pipeline(base_steps)


def evaluate(df: pd.DataFrame, cols, feature_cols: list[str], mode: str) -> dict:
    families = df[cols.family_col].astype(str)
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    y_score = np.zeros(len(df), dtype=float)

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask
        x_train = df.loc[train_mask, feature_cols].replace([np.inf, -np.inf], np.nan)
        x_test = df.loc[test_mask, feature_cols].replace([np.inf, -np.inf], np.nan)

        requested_pca = None
        if mode == "esm2_pca16":
            requested_pca = 16
        elif mode == "esm2_pca32":
            requested_pca = 32
        elif mode == "fusion_pca16":
            requested_pca = 32

        if requested_pca is not None:
            requested_pca = max(1, min(requested_pca, x_train.shape[0] - 1, x_train.shape[1]))

        model = make_pipeline(mode, requested_pca)
        model.fit(x_train, df.loc[train_mask, cols.label_col])
        y_score[test_mask.values] = model.predict_proba(x_test)[:, 1]

    pr_auc = float(average_precision_score(y_true, y_score))
    ws = weighted_spearman(y_score, y_eff, y_true)
    cls = cls_score(pr_auc, ws)
    return {
        "mode": mode,
        "n_features": len(feature_cols),
        "pr_auc": pr_auc,
        "weighted_spearman": ws,
        "cls": cls,
    }


def main() -> None:
    data_dir = Path("data/raw")
    out_path = Path("outputs/benchmark_results.json")

    merged, cols, handcrafted_cols = load_base(data_dir)
    esm2_df = load_esm2(data_dir)
    full = merged.merge(esm2_df, on="rt_name", how="inner")
    esm2_cols = [c for c in full.columns if c.startswith("esm2_")]

    results = []
    results.append(evaluate(full, cols, handcrafted_cols, "handcrafted"))
    results.append(evaluate(full, cols, esm2_cols, "esm2_pca16"))
    results.append(evaluate(full, cols, esm2_cols, "esm2_pca32"))
    results.append(evaluate(full, cols, handcrafted_cols + esm2_cols, "fusion_pca16"))

    results = sorted(results, key=lambda x: x["cls"], reverse=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
