#!/usr/bin/env python3
"""Train LOFO candidates augmented with strict ESM2 nearest-neighbor features.

The key point is leakage control. For each outer LOFO fold:
- test-family ESM2 features are computed using only training families;
- training rows' ESM2 features are computed using only other training families,
  excluding the row's own family. This prevents a training row from getting an
  unrealistically easy same-family / self neighbor feature that will not exist for
  held-out-family inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analyze_feature_importance import assign_group, normalize01
from baseline_lofo import cls_score, prepare_feature_table, weighted_spearman


DEFAULT_REMOVED_GROUPS = "catalytic_triad|metadata|physicochemical|sasa|thermostability"
HIGH_EFF_THRESHOLD = 8.0
SIM_FEATURES = [
    "esm2_max_sim_active",
    "esm2_mean_top3_sim_active",
    "esm2_max_sim_inactive",
    "esm2_mean_top3_sim_inactive",
    "esm2_delta_max_active_inactive",
    "esm2_delta_top3_active_inactive",
    "esm2_max_sim_high_eff",
    "esm2_mean_top3_sim_high_eff",
    "esm2_nn_efficiency",
    "esm2_top3_efficiency",
    "esm2_top5_weighted_efficiency",
    "esm2_top5_active_fraction",
    "esm2_top10_active_fraction",
    "esm2_mean_top5_similarity",
]


def parse_removed_groups(text: str) -> set[str]:
    return {x for x in text.strip().split("|") if x}


def load_esm2(data_dir: Path, names: Iterable[str]) -> np.ndarray:
    z = np.load(data_dir / "esm2_embeddings.npz", allow_pickle=True)
    emb_names = [str(x) for x in z["names"]]
    emb = np.asarray(z["embeddings"], dtype=np.float64)
    lookup = {name: i for i, name in enumerate(emb_names)}
    idx = [lookup[str(name)] for name in names]
    x = emb[idx]
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


def _top_mean(values: np.ndarray, k: int) -> float:
    if values.size == 0:
        return 0.0
    k = min(k, values.size)
    return float(np.sort(values)[-k:].mean())


def _max(values: np.ndarray) -> float:
    return float(values.max()) if values.size else 0.0


def compute_similarity_matrix_features(
    emb: np.ndarray,
    df: pd.DataFrame,
    cols,
    score_indices: np.ndarray,
    ref_indices: np.ndarray,
) -> pd.DataFrame:
    labels = df[cols.label_col].to_numpy(dtype=int)
    eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    families = df[cols.family_col].astype(str).to_numpy()
    rows = []
    for i in score_indices:
        # Exclude the scored row's family to mimic held-out-family inference.
        refs = np.array([j for j in ref_indices if families[j] != families[i]], dtype=int)
        if refs.size == 0:
            rows.append({name: 0.0 for name in SIM_FEATURES})
            continue
        sims = emb[refs] @ emb[i]
        ref_labels = labels[refs]
        ref_eff = eff[refs]

        active_sims = sims[ref_labels == 1]
        inactive_sims = sims[ref_labels == 0]
        high_eff_sims = sims[ref_eff >= HIGH_EFF_THRESHOLD]

        order = np.argsort(sims)[::-1]
        top3 = order[: min(3, len(order))]
        top5 = order[: min(5, len(order))]
        top10 = order[: min(10, len(order))]
        top5_sims = sims[top5]
        # Similarities can be negative; shift top-k weights to positive for weighted avg.
        weights = top5_sims - top5_sims.min() + 1e-6
        weighted_eff = float(np.sum(weights * ref_eff[top5]) / np.sum(weights)) if top5.size else 0.0

        max_active = _max(active_sims)
        max_inactive = _max(inactive_sims)
        top3_active = _top_mean(active_sims, 3)
        top3_inactive = _top_mean(inactive_sims, 3)
        row = {
            "esm2_max_sim_active": max_active,
            "esm2_mean_top3_sim_active": top3_active,
            "esm2_max_sim_inactive": max_inactive,
            "esm2_mean_top3_sim_inactive": top3_inactive,
            "esm2_delta_max_active_inactive": max_active - max_inactive,
            "esm2_delta_top3_active_inactive": top3_active - top3_inactive,
            "esm2_max_sim_high_eff": _max(high_eff_sims),
            "esm2_mean_top3_sim_high_eff": _top_mean(high_eff_sims, 3),
            "esm2_nn_efficiency": float(ref_eff[order[0]]) if order.size else 0.0,
            "esm2_top3_efficiency": float(ref_eff[top3].mean()) if top3.size else 0.0,
            "esm2_top5_weighted_efficiency": weighted_eff,
            "esm2_top5_active_fraction": float(ref_labels[top5].mean()) if top5.size else 0.0,
            "esm2_top10_active_fraction": float(ref_labels[top10].mean()) if top10.size else 0.0,
            "esm2_mean_top5_similarity": float(top5_sims.mean()) if top5.size else 0.0,
        }
        rows.append(row)
    return pd.DataFrame(rows, index=score_indices)


def build_classifier(kind: str) -> Pipeline:
    if kind == "et160":
        model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", model)])
    if kind == "et320":
        model = ExtraTreesClassifier(n_estimators=320, min_samples_leaf=2, class_weight="balanced", random_state=43, n_jobs=-1)
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", model)])
    if kind == "rf240":
        model = RandomForestClassifier(n_estimators=240, min_samples_leaf=2, class_weight="balanced", random_state=44, n_jobs=-1)
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", model)])
    if kind == "logreg":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear", random_state=42)),
        ])
    raise ValueError(kind)


def build_regressor(kind: str) -> Pipeline:
    if kind == "rf140":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("reg", RandomForestRegressor(n_estimators=140, min_samples_leaf=2, random_state=42, n_jobs=-1))])
    if kind == "rf280":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("reg", RandomForestRegressor(n_estimators=280, min_samples_leaf=2, random_state=43, n_jobs=-1))])
    if kind == "ridge":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))])
    raise ValueError(kind)


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        f1 = float(f1_score(y_true, (y_score >= t).astype(int), zero_division=0))
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def score(y_true: np.ndarray, y_eff: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    pr = float(average_precision_score(y_true, pred))
    ws = weighted_spearman(pred, y_eff, y_true)
    return {"pr_auc": pr, "weighted_spearman": ws, "cls": cls_score(pr, ws)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/similarity_augmented"))
    parser.add_argument("--removed-groups", type=str, default=DEFAULT_REMOVED_GROUPS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, cols, feature_cols = prepare_feature_table(args.data_dir)
    removed_groups = parse_removed_groups(args.removed_groups)
    kept = [f for f in feature_cols if assign_group(f) not in removed_groups]
    emb = load_esm2(args.data_dir, df[cols.name_col])

    families = df[cols.family_col].astype(str)
    y_true = df[cols.label_col].to_numpy(dtype=int)
    y_eff = df[cols.efficiency_col].fillna(0).to_numpy(dtype=float)
    n = len(df)

    feature_modes = {
        "sim_only": SIM_FEATURES,
        "base_plus_sim": kept + SIM_FEATURES,
    }
    clf_kinds = ["et160", "et320", "rf240", "logreg"]
    reg_kinds = ["rf140", "rf280", "ridge"]
    weights = [0.0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 1.0]

    predictions: dict[str, dict[str, np.ndarray]] = {}
    oof_sim_features = pd.DataFrame(index=np.arange(n), columns=SIM_FEATURES, dtype=float)

    for feature_mode, mode_features in feature_modes.items():
        for clf_kind in clf_kinds:
            key = f"{feature_mode}__clf_{clf_kind}"
            predictions[key] = {"clf": np.zeros(n), "reg": np.zeros(n)}
        for reg_kind in reg_kinds:
            key = f"{feature_mode}__reg_{reg_kind}"
            predictions[key] = {"clf": np.zeros(n), "reg": np.zeros(n)}

    for family in sorted(families.unique()):
        test_mask = families == family
        train_mask = ~test_mask
        train_idx = np.flatnonzero(train_mask.to_numpy())
        test_idx = np.flatnonzero(test_mask.to_numpy())

        sim_train = compute_similarity_matrix_features(emb, df, cols, train_idx, train_idx)
        sim_test = compute_similarity_matrix_features(emb, df, cols, test_idx, train_idx)
        oof_sim_features.loc[test_idx, SIM_FEATURES] = sim_test[SIM_FEATURES].to_numpy()

        train_aug = pd.concat([df.loc[train_idx, kept].reset_index(drop=True), sim_train.reset_index(drop=True)], axis=1)
        test_aug = pd.concat([df.loc[test_idx, kept].reset_index(drop=True), sim_test.reset_index(drop=True)], axis=1)

        for feature_mode, mode_features in feature_modes.items():
            x_train = train_aug[mode_features]
            x_test = test_aug[mode_features]
            for clf_kind in clf_kinds:
                model = build_classifier(clf_kind)
                model.fit(x_train, df.loc[train_idx, cols.label_col])
                predictions[f"{feature_mode}__clf_{clf_kind}"]["clf"][test_idx] = model.predict_proba(x_test)[:, 1]
            for reg_kind in reg_kinds:
                model = build_regressor(reg_kind)
                model.fit(x_train, df.loc[train_idx, cols.efficiency_col].fillna(0))
                predictions[f"{feature_mode}__reg_{reg_kind}"]["reg"][test_idx] = model.predict(x_test)

        print(f"[LOFO] family={family:>20} train={train_mask.sum():>3} test={test_mask.sum():>3}")

    # Evaluate single models and all clf/reg blends within the same feature mode.
    rows = []
    cached_single: dict[str, np.ndarray] = {}
    for key, pred_parts in predictions.items():
        if "__clf_" in key:
            pred = pred_parts["clf"]
            cached_single[key] = pred
            rows.append({"candidate": key, "feature_mode": key.split("__")[0], "clf": key.split("__clf_")[1], "reg": "", "w_clf": 1.0, "w_reg": 0.0, **score(y_true, y_eff, pred)})
        elif "__reg_" in key:
            pred = normalize01(pred_parts["reg"])
            cached_single[key] = pred
            rows.append({"candidate": key, "feature_mode": key.split("__")[0], "clf": "", "reg": key.split("__reg_")[1], "w_clf": 0.0, "w_reg": 1.0, **score(y_true, y_eff, pred)})

    for feature_mode in feature_modes:
        clf_keys = [k for k in cached_single if k.startswith(feature_mode + "__clf_")]
        reg_keys = [k for k in cached_single if k.startswith(feature_mode + "__reg_")]
        for ck in clf_keys:
            for rk in reg_keys:
                clf_pred = cached_single[ck]
                reg_pred = cached_single[rk]
                for w in weights:
                    pred = w * clf_pred + (1 - w) * reg_pred
                    rows.append({
                        "candidate": f"{feature_mode}__{ck.split('__clf_')[1]}__{rk.split('__reg_')[1]}__w{w:.2f}",
                        "feature_mode": feature_mode,
                        "clf": ck.split("__clf_")[1],
                        "reg": rk.split("__reg_")[1],
                        "w_clf": w,
                        "w_reg": 1 - w,
                        **score(y_true, y_eff, pred),
                    })

    results = pd.DataFrame(rows).sort_values(["cls", "pr_auc", "weighted_spearman"], ascending=False)
    results.to_csv(args.output_dir / "search_results.csv", index=False)
    best = results.iloc[0].to_dict()
    (args.output_dir / "best_config.json").write_text(json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")
    print("BEST")
    print(json.dumps(best, indent=2, ensure_ascii=False))

    # Reconstruct best prediction.
    if best["reg"] == "":
        best_pred = cached_single[f"{best['feature_mode']}__clf_{best['clf']}"]
    elif best["clf"] == "":
        best_pred = cached_single[f"{best['feature_mode']}__reg_{best['reg']}"]
    else:
        best_pred = best["w_clf"] * cached_single[f"{best['feature_mode']}__clf_{best['clf']}"] + best["w_reg"] * cached_single[f"{best['feature_mode']}__reg_{best['reg']}"]

    threshold, best_f1 = choose_threshold(y_true, best_pred)
    oof = df[[cols.name_col, cols.family_col, cols.label_col, cols.efficiency_col]].copy()
    oof = pd.concat([oof, oof_sim_features.reset_index(drop=True)], axis=1)
    oof["predicted_active"] = (best_pred >= threshold).astype(int)
    oof["predicted_score"] = best_pred
    predictions_csv = oof[[cols.name_col, "predicted_active", "predicted_score"]].rename(columns={cols.name_col: "rt_name"})
    kaggle_csv = predictions_csv[["rt_name", "predicted_score"]]

    metrics = {
        **best,
        "best_f1_threshold": threshold,
        "best_f1": best_f1,
        "removed_groups": sorted(removed_groups),
        "n_base_features": len(kept),
        "n_similarity_features": len(SIM_FEATURES),
    }
    oof.to_csv(args.output_dir / "oof_predictions.csv", index=False)
    predictions_csv.to_csv(args.output_dir / "predictions.csv", index=False)
    kaggle_csv.to_csv(args.output_dir / "kaggle_submission.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "similarity_feature_names.txt").write_text("\n".join(SIM_FEATURES) + "\n", encoding="utf-8")
    print(f"saved -> {args.output_dir}")


if __name__ == "__main__":
    main()
