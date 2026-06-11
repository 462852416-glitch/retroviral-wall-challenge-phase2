#!/usr/bin/env python3
"""Retroviral Wall Challenge baseline.

第一版目标：
- 读 rt_sequences.csv + handcrafted_features.csv
- 自动适配常见列名
- 按 family 做 Leave-One-Family-Out
- 输出 OOF 预测 + submission + metrics

这个版本故意保守，先把比赛流程走通。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ColumnSpec:
    name_col: str
    family_col: str
    label_col: str
    efficiency_col: str | None


def find_first_column(df: pd.DataFrame, candidates: Iterable[str], required: bool = True) -> str | None:
    lowered = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    if required:
        raise ValueError(f"Missing required column. Tried: {list(candidates)}. Available: {list(df.columns)}")
    return None


def detect_columns(rt_df: pd.DataFrame) -> ColumnSpec:
    name_col = find_first_column(rt_df, ["rt_name", "name", "id", "rt"])
    family_col = find_first_column(rt_df, ["family", "rt_family", "lineage", "group"])
    label_col = find_first_column(
        rt_df,
        ["active", "is_active", "label", "activity", "active_inactive", "class"],
    )
    efficiency_col = find_first_column(
        rt_df,
        [
            "pe_efficiency",
            "pe_efficiency_pct",
            "efficiency",
            "prime_editing_efficiency",
            "pe_efficiency_percent",
        ],
        required=False,
    )
    return ColumnSpec(
        name_col=name_col,
        family_col=family_col,
        label_col=label_col,
        efficiency_col=efficiency_col,
    )


def normalize_label(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        vals = series.fillna(0)
        unique_vals = set(pd.unique(vals))
        if unique_vals.issubset({0, 1}):
            return vals.astype(int)
        # 非 0/1 数值则按 >0 视作 active
        return (vals > 0).astype(int)

    lowered = series.astype(str).str.strip().str.lower()
    mapping = {
        "active": 1,
        "inactive": 0,
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    out = lowered.map(mapping)
    if out.isna().any():
        bad = series[out.isna()].unique().tolist()
        raise ValueError(f"Unsupported label values: {bad}")
    return out.astype(int)


def prepare_feature_table(data_dir: Path) -> tuple[pd.DataFrame, ColumnSpec, list[str]]:
    rt_path = data_dir / "rt_sequences.csv"
    feat_path = data_dir / "handcrafted_features.csv"

    if not rt_path.exists():
        raise FileNotFoundError(f"Missing {rt_path}")
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}")

    rt_df = pd.read_csv(rt_path)
    feat_df = pd.read_csv(feat_path)
    cols = detect_columns(rt_df)

    feat_name_col = find_first_column(feat_df, ["rt_name", "name", "id", "rt"])

    merged = rt_df.merge(
        feat_df,
        left_on=cols.name_col,
        right_on=feat_name_col,
        how="inner",
        suffixes=("", "_feat"),
    )
    if merged.empty:
        raise ValueError("Merged feature table is empty. Check name columns in rt_sequences.csv / handcrafted_features.csv")

    exclude = {
        cols.name_col,
        cols.family_col,
        cols.label_col,
        feat_name_col,
    }
    if cols.efficiency_col:
        exclude.add(cols.efficiency_col)

    numeric_feature_cols = [
        c for c in merged.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(merged[c])
    ]
    if not numeric_feature_cols:
        raise ValueError("No numeric handcrafted feature columns found after merge.")

    merged[cols.label_col] = normalize_label(merged[cols.label_col])
    return merged, cols, numeric_feature_cols


def weighted_spearman(y_score: np.ndarray, y_eff: np.ndarray, y_true: np.ndarray) -> float:
    """尽量贴近官方 evaluate.py 的 weighted spearman 定义。"""
    weights = np.maximum(y_eff, 0) + 0.01

    pred_ranks = np.argsort(np.argsort(y_score)).astype(float)
    true_ranks = np.argsort(np.argsort(y_eff)).astype(float)

    w = weights.astype(float)
    w = w / w.sum()

    mu_p = np.dot(w, pred_ranks)
    mu_t = np.dot(w, true_ranks)

    dp = pred_ranks - mu_p
    dt = true_ranks - mu_t
    cov = np.sum(w * dp * dt)
    std_p = np.sqrt(np.sum(w * dp ** 2))
    std_t = np.sqrt(np.sum(w * dt ** 2))

    if std_p < 1e-12 or std_t < 1e-12:
        return 0.0

    corr = cov / (std_p * std_t)
    return float(max(0.0, corr))


def cls_score(pr_auc: float, ws: float) -> float:
    if pr_auc <= 0 or ws <= 0:
        return 0.0
    return float(2 * pr_auc * ws / (pr_auc + ws))


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=5000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )


def run_lofo(df: pd.DataFrame, cols: ColumnSpec, feature_cols: list[str]) -> pd.DataFrame:
    families = df[cols.family_col].astype(str)
    oof_scores = np.zeros(len(df), dtype=float)

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask

        train_df = df.loc[train_mask]
        test_df = df.loc[test_mask]

        model = build_model()
        model.fit(train_df[feature_cols], train_df[cols.label_col])
        probs = model.predict_proba(test_df[feature_cols])[:, 1]
        oof_scores[test_mask.values] = probs

        print(f"[LOFO] family={family:>20} train={train_mask.sum():>3} test={test_mask.sum():>3}")

    out = df[[cols.name_col, cols.family_col, cols.label_col]].copy()
    if cols.efficiency_col:
        out[cols.efficiency_col] = df[cols.efficiency_col]
    out["predicted_score"] = oof_scores
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    merged, cols, feature_cols = prepare_feature_table(args.data_dir)
    oof = run_lofo(merged, cols, feature_cols)

    y_true = oof[cols.label_col].to_numpy(dtype=int)
    y_score = oof["predicted_score"].to_numpy(dtype=float)

    if cols.efficiency_col:
        y_eff = merged[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    else:
        y_eff = y_true.astype(float)

    pr_auc = float(average_precision_score(y_true, y_score))
    ws = weighted_spearman(y_score=y_score, y_eff=y_eff, y_true=y_true)
    cls = cls_score(pr_auc, ws)

    metrics = {
        "n_samples": int(len(oof)),
        "n_families": int(oof[cols.family_col].nunique()),
        "n_features": int(len(feature_cols)),
        "pr_auc": pr_auc,
        "weighted_spearman": ws,
        "cls": cls,
        "columns": {
            "name_col": cols.name_col,
            "family_col": cols.family_col,
            "label_col": cols.label_col,
            "efficiency_col": cols.efficiency_col,
        },
    }

    oof_path = args.output_dir / "oof_predictions.csv"
    sub_path = args.output_dir / "submission.csv"
    metrics_path = args.output_dir / "metrics.json"

    oof.to_csv(oof_path, index=False)
    oof[[cols.name_col, "predicted_score"]].rename(columns={cols.name_col: "rt_name"}).to_csv(sub_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSaved:")
    print(f"- {oof_path}")
    print(f"- {sub_path}")
    print(f"- {metrics_path}")
    print("\nMetrics:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
