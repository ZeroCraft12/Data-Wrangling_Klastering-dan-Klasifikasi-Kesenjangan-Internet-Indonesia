import importlib.util
import json
import os
import time
from pathlib import Path

import h3
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import (
    H3_RES,
    LEAKAGE_FORBIDDEN_IN_X,
    PREDICTOR_X_COLUMNS,
    PRODUCED_DIR,
    RANDOM_STATE,
    REFINED_DIR,
    UNDERPERFORMING_DOWNLOAD_MBPS,
    UNDERPERFORMING_LATENCY_MS,
)
from src.outlier_scaling import _is_binary_01, _select_log1p_cols

THRESHOLDS = np.round(np.linspace(0.10, 0.85, 76), 2)
BOOTSTRAP_ITERS = 1000


class Log1pRobustTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p to skewed continuous columns and robust median/IQR scaling with std fallback; keep {0,1} untouched."""

    def fit(self, X, y=None):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = list(df.columns)
        binary_set = {col for col in cols if _is_binary_01(df[col])}
        cont_cols = [col for col in cols if col not in binary_set]
        log_cols = _select_log1p_cols(df, cont_cols)

        self.feature_names_in_ = np.array(cols, dtype=object)
        self.binary_indices_ = [i for i, col in enumerate(cols) if col in binary_set]
        self.cont_indices_ = [i for i, col in enumerate(cols) if col not in binary_set]
        self.log1p_indices_ = [i for i, col in enumerate(cols) if col in log_cols]

        arr = df.to_numpy(dtype=np.float64, copy=True)
        if self.log1p_indices_:
            arr[:, self.log1p_indices_] = np.log1p(arr[:, self.log1p_indices_])

        self.centers_ = np.zeros(len(cols), dtype=np.float64)
        self.scales_ = np.ones(len(cols), dtype=np.float64)
        for i in self.cont_indices_:
            col_fit = arr[:, i]
            center = float(np.median(col_fit))
            q25, q75 = np.percentile(col_fit, [25.0, 75.0])
            iqr = float(q75 - q25)
            if iqr <= 1e-12:
                std_val = float(np.std(col_fit))
                scale = std_val if std_val > 1e-12 else 1.0
            else:
                scale = iqr
            self.centers_[i] = center
            self.scales_[i] = scale
        return self

    def transform(self, X):
        arr = (
            X.to_numpy(dtype=np.float64, copy=True)
            if isinstance(X, pd.DataFrame)
            else np.array(X, dtype=np.float64, copy=True)
        )
        if self.log1p_indices_:
            arr[:, self.log1p_indices_] = np.log1p(arr[:, self.log1p_indices_])
        return (arr - self.centers_) / self.scales_

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


def _build_model_specs() -> dict[str, dict]:
    return {
        "dummy_majority": {
            "label": "Dummy (Most Frequent)",
            "estimator": DummyClassifier(strategy="most_frequent"),
            "uses_decision_function": False,
            "is_dummy": True,
            "parallel_folds": False,
        },
        "logreg_balanced": {
            "label": "Logistic Regression",
            "estimator": Pipeline([
                ("scaler", Log1pRobustTransformer()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            "uses_decision_function": False,
            "is_dummy": False,
            "parallel_folds": False,
        },
        "svc_rbf": {
            "label": "SVC (RBF + Platt)",
            "estimator": Pipeline([
                ("scaler", Log1pRobustTransformer()),
                # Omit probability kwarg (default False in sklearn 1.9) + inner-OOF Platt avoids nested libsvm CV.
                ("clf", SVC(kernel="rbf", class_weight="balanced", C=1.0, cache_size=1000, random_state=RANDOM_STATE)),
            ]),
            "uses_decision_function": True,
            "is_dummy": False,
            "parallel_folds": True,
        },
        "rf_balanced": {
            "label": "Random Forest",
            "estimator": RandomForestClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "uses_decision_function": False,
            "is_dummy": False,
            "parallel_folds": False,
        },
        "lgbm_balanced": {
            "label": "LightGBM",
            "estimator": LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
            "uses_decision_function": False,
            "is_dummy": False,
            "parallel_folds": False,
        },
    }


def _safe_logit(p: np.ndarray) -> np.ndarray:
    """Compute numerically stable log-odds from probabilities clipped to [1e-6, 1 - 1e-6]."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _compute_calibration_metrics(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> dict:
    """Compute Brier score, 10-bin ECE, mean predicted probability, and 10-bin reliability curve."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    n_total = len(p_arr)
    brier = float(brier_score_loss(y_arr, p_arr)) if n_total > 0 else 0.0
    mean_pred_prob = float(np.mean(p_arr)) if n_total > 0 else 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability_curve = []
    for b in range(n_bins):
        lo = float(bin_edges[b])
        hi = float(bin_edges[b + 1])
        mask = (p_arr >= lo) & (p_arr <= hi) if b == 0 else (p_arr > lo) & (p_arr <= hi)
        n_bin = int(mask.sum())
        if n_bin > 0:
            mean_pred = float(np.mean(p_arr[mask]))
            frac_pos = float(np.mean(y_arr[mask]))
            ece += (n_bin / n_total) * abs(frac_pos - mean_pred)
            reliability_curve.append({
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "n": n_bin,
                "mean_pred": round(mean_pred, 6),
                "frac_pos": round(frac_pos, 6),
            })
        else:
            reliability_curve.append({
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "n": 0,
                "mean_pred": None,
                "frac_pos": None,
            })

    return {
        "brier_score": round(brier, 6),
        "ece_10bin": round(float(ece), 6),
        "mean_pred_prob": round(mean_pred_prob, 6),
        "reliability_curve": reliability_curve,
    }


def _extract_pos_proba(estimator, X: pd.DataFrame) -> np.ndarray:
    probs = estimator.predict_proba(X)
    classes = list(estimator.classes_)
    if 1 in classes:
        return probs[:, classes.index(1)]
    return np.zeros(len(X), dtype=np.float64)


def _predict_calibrated(raw_model, platt_model, X_input: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (calibrated_prob, raw_prob) using raw model probabilities passed through Platt logistic scaling."""
    prob_raw = _extract_pos_proba(raw_model, X_input)
    prob_cal = platt_model.predict_proba(_safe_logit(prob_raw).reshape(-1, 1))[:, 1]
    return prob_cal, prob_raw


def _tune_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best_t = 0.5
    best_f1 = -1.0
    for t in THRESHOLDS:
        f1 = f1_score(y_true, (prob >= t).astype(int), pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return round(best_t, 2)


def _fit_predict_outer_fold(
    fold_idx: int,
    spec: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
) -> dict:
    assert set(groups[tr_idx]).isdisjoint(set(groups[val_idx])), f"Group leakage in outer fold {fold_idx}"
    X_tr, y_tr, g_tr = X.iloc[tr_idx], y[tr_idx], groups[tr_idx]
    X_val = X.iloc[val_idx]

    if spec.get("is_dummy", False):
        t_fit0 = time.perf_counter()
        _ = clone(spec["estimator"]).fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - t_fit0
        t_pred0 = time.perf_counter()
        val_prob_raw = np.full(len(val_idx), float(y_tr.mean()), dtype=np.float64)
        val_prob_cal = val_prob_raw.copy()
        val_pred = np.zeros(len(val_idx), dtype=int)
        pred_sec = time.perf_counter() - t_pred0
        return {
            "fold": fold_idx,
            "val_idx": val_idx,
            "val_prob": val_prob_cal,
            "val_prob_raw": val_prob_raw,
            "val_pred": val_pred,
            "threshold": 0.5,
            "fit_sec": fit_sec,
            "pred_sec": pred_sec,
        }

    inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    inner_signal = np.zeros(len(tr_idx), dtype=np.float64)

    t_fit0 = time.perf_counter()
    for in_tr, in_val in inner_cv.split(X_tr, y_tr, g_tr):
        assert set(g_tr[in_tr]).isdisjoint(set(g_tr[in_val])), "Group leakage in inner fold"
        est_in = clone(spec["estimator"]).fit(X_tr.iloc[in_tr], y_tr[in_tr])
        if spec["uses_decision_function"]:
            inner_signal[in_val] = est_in.decision_function(X_tr.iloc[in_val])
        else:
            inner_raw = _extract_pos_proba(est_in, X_tr.iloc[in_val])
            inner_signal[in_val] = _safe_logit(inner_raw)

    platt = LogisticRegression(C=1e6, random_state=RANDOM_STATE).fit(inner_signal.reshape(-1, 1), y_tr)
    inner_prob_cal = platt.predict_proba(inner_signal.reshape(-1, 1))[:, 1]
    tuned_t = _tune_threshold(y_tr, inner_prob_cal)

    est_out = clone(spec["estimator"]).fit(X_tr, y_tr)
    fit_sec = time.perf_counter() - t_fit0

    t_pred0 = time.perf_counter()
    if spec["uses_decision_function"]:
        val_signal = est_out.decision_function(X_val)
        val_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(val_signal, -50.0, 50.0)))
    else:
        val_prob_raw = _extract_pos_proba(est_out, X_val)
        val_signal = _safe_logit(val_prob_raw)
    val_prob_cal = platt.predict_proba(val_signal.reshape(-1, 1))[:, 1]
    pred_sec = time.perf_counter() - t_pred0

    val_pred = (val_prob_cal >= tuned_t).astype(int)
    return {
        "fold": fold_idx,
        "val_idx": val_idx,
        "val_prob": val_prob_cal,
        "val_prob_raw": val_prob_raw,
        "val_pred": val_pred,
        "threshold": tuned_t,
        "fit_sec": fit_sec,
        "pred_sec": pred_sec,
    }


def _compute_binary_metrics(y_true: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    cal = _compute_calibration_metrics(y_true, prob, n_bins=10)
    return {
        "n_cells": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "pos_rate": round(float(y_true.mean()), 4),
        "f1_pos": round(float(f1_score(y_true, pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4) if has_both else None,
        "precision_pos": round(float(precision_score(y_true, pred, pos_label=1, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(y_true, pred, pos_label=1, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "fpr": round(float(fp / (fp + tn)), 4) if (fp + tn) > 0 else 0.0,
        "brier_score": cal["brier_score"],
        "ece_10bin": cal["ece_10bin"],
        "mean_pred_prob": cal["mean_pred_prob"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _compute_bootstrap_ci_from_weights(
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    draw_weights_fn,
    n_boot: int,
) -> dict:
    order = np.argsort(-prob, kind="mergesort")
    y_s = y_true[order]
    p_s = prob[order]
    is_last = np.r_[p_s[:-1] != p_s[1:], True]
    cell_code = 2 * y_true + pred
    sq_err = (prob - y_true) ** 2

    roc_vals = np.empty(n_boot, dtype=np.float64)
    pr_vals = np.empty(n_boot, dtype=np.float64)
    f1_pos_vals = np.empty(n_boot, dtype=np.float64)
    f1_mac_vals = np.empty(n_boot, dtype=np.float64)
    brier_vals = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        w_orig = draw_weights_fn()
        w = w_orig[order]
        tp_cum = np.cumsum(w * y_s)[is_last]
        fp_cum = np.cumsum(w * (1 - y_s))[is_last]
        n_pos = tp_cum[-1]
        n_neg = fp_cum[-1]
        if n_pos > 0 and n_neg > 0:
            tpr = np.r_[0.0, tp_cum / n_pos]
            fpr = np.r_[0.0, fp_cum / n_neg]
            roc_vals[b] = np.trapezoid(tpr, fpr)
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
            rec = tp_cum / n_pos
            pr_vals[b] = np.sum((rec - np.r_[0.0, rec[:-1]]) * prec)
        else:
            roc_vals[b] = np.nan
            pr_vals[b] = np.nan

        tn, fp, fn, tp = np.bincount(cell_code, weights=w_orig, minlength=4)
        f1_p = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        f1_n = (2.0 * tn) / (2.0 * tn + fn + fp) if (2.0 * tn + fn + fp) > 0 else 0.0
        f1_pos_vals[b] = f1_p
        f1_mac_vals[b] = 0.5 * (f1_p + f1_n)
        total_w = float(np.sum(w_orig))
        brier_vals[b] = float(np.dot(w_orig, sq_err) / total_w) if total_w > 0 else np.nan

    def _ci_bounds(arr: np.ndarray) -> list[float]:
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_boot": int(n_boot),
        "pr_auc_ci95": _ci_bounds(pr_vals),
        "roc_auc_ci95": _ci_bounds(roc_vals),
        "f1_pos_ci95": _ci_bounds(f1_pos_vals),
        "f1_macro_ci95": _ci_bounds(f1_mac_vals),
        "brier_score_ci95": _ci_bounds(brier_vals),
    }


def _bootstrap_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    n_boot: int = BOOTSTRAP_ITERS,
    random_state: int = RANDOM_STATE,
) -> dict:
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    probs_uniform = np.full(n, 1.0 / n)
    res = _compute_bootstrap_ci_from_weights(
        y_true, prob, pred, lambda: rng.multinomial(n, probs_uniform), n_boot
    )
    return {"method": "cell_iid_bootstrap", **res}


def _province_cluster_bootstrap_ci(
    y_true: np.ndarray,
    prob: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOTSTRAP_ITERS,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Resample G unique province (adm1_pcode) clusters with replacement for spatially aware 95% CIs."""
    rng = np.random.default_rng(random_state)
    unique_groups, inv = np.unique(groups, return_inverse=True)
    n_clusters = len(unique_groups)
    probs_uniform = np.full(n_clusters, 1.0 / n_clusters)

    def _draw_cluster_weights():
        cluster_counts = rng.multinomial(n_clusters, probs_uniform)
        return cluster_counts[inv]

    res = _compute_bootstrap_ci_from_weights(y_true, prob, pred, _draw_cluster_weights, n_boot)
    return {"method": "province_cluster_bootstrap", "n_clusters": int(n_clusters), **res}


def _slice_error_analysis(meas: pd.DataFrame, y: np.ndarray, prob: np.ndarray, pred: np.ndarray) -> dict:
    by_pulau = {}
    for pulau_name in sorted(meas["pulau"].unique()):
        mask = (meas["pulau"] == pulau_name).to_numpy()
        by_pulau[str(pulau_name)] = _compute_binary_metrics(y[mask], prob[mask], pred[mask])

    by_urban = {}
    for flag, label in ((1, "urban"), (0, "rural")):
        mask = (meas["is_urban"] == flag).to_numpy()
        by_urban[label] = _compute_binary_metrics(y[mask], prob[mask], pred[mask])
    return {"by_pulau": by_pulau, "by_is_urban": by_urban}


def _evaluate_cv_scheme(
    scheme_name: str,
    splitter,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    meas: pd.DataFrame,
    specs: dict[str, dict],
    with_ci_and_slices: bool,
) -> tuple[dict, dict[str, dict]]:
    splits = list(splitter.split(X, y, groups))
    fold_info = [
        {
            "fold": i,
            "n_val": int(len(val_idx)),
            "n_provinces_val": int(len(set(groups[val_idx]))),
            "val_pos_rate": round(float(y[val_idx].mean()), 4),
        }
        for i, (_, val_idx) in enumerate(splits)
    ]

    model_results = {}
    oof_store = {}
    summary_keys = [
        "f1_pos",
        "f1_macro",
        "pr_auc",
        "roc_auc",
        "precision_pos",
        "recall_pos",
        "accuracy",
        "brier_score",
        "ece_10bin",
    ]

    for name, spec in specs.items():
        t_wall0 = time.perf_counter()
        if spec["parallel_folds"]:
            n_workers = min(len(splits), os.cpu_count() or 1)
            fold_outs = joblib.Parallel(n_jobs=n_workers)(
                joblib.delayed(_fit_predict_outer_fold)(i, spec, X, y, groups, tr_idx, val_idx)
                for i, (tr_idx, val_idx) in enumerate(splits)
            )
        else:
            fold_outs = [
                _fit_predict_outer_fold(i, spec, X, y, groups, tr_idx, val_idx)
                for i, (tr_idx, val_idx) in enumerate(splits)
            ]
        wall_sec = time.perf_counter() - t_wall0

        oof_prob = np.zeros(len(y), dtype=np.float64)
        oof_prob_raw = np.zeros(len(y), dtype=np.float64)
        oof_pred = np.zeros(len(y), dtype=int)
        fold_ids = np.zeros(len(y), dtype=int)
        thresholds = []
        fold_metrics = []
        fit_secs = []
        pred_secs = []

        for out in fold_outs:
            v_idx = out["val_idx"]
            oof_prob[v_idx] = out["val_prob"]
            oof_prob_raw[v_idx] = out["val_prob_raw"]
            oof_pred[v_idx] = out["val_pred"]
            fold_ids[v_idx] = out["fold"]
            thresholds.append(out["threshold"])
            fit_secs.append(out["fit_sec"])
            pred_secs.append(out["pred_sec"])
            fm = _compute_binary_metrics(y[v_idx], out["val_prob"], out["val_pred"])
            fm["fold"] = out["fold"]
            fm["threshold"] = out["threshold"]
            fold_metrics.append(fm)

        fold_summary = {}
        for k in summary_keys:
            vals = [fm[k] for fm in fold_metrics if fm[k] is not None]
            fold_summary[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
            }

        entry = {
            "label": spec["label"],
            "oof_metrics": _compute_binary_metrics(y, oof_prob, oof_pred),
            "fold_mean_std": fold_summary,
            "tuned_thresholds": thresholds,
            "median_threshold": round(float(np.median(thresholds)), 4),
            "timing_sec": {
                "wall_clock_cv": round(float(wall_sec), 2),
                "fit_sum": round(float(sum(fit_secs)), 2),
                "predict_sum": round(float(sum(pred_secs)), 2),
            },
            "per_fold": fold_metrics,
        }
        if with_ci_and_slices:
            entry["calibration_raw"] = _compute_calibration_metrics(y, oof_prob_raw, n_bins=10)
            entry["calibration_calibrated"] = _compute_calibration_metrics(y, oof_prob, n_bins=10)
            entry["bootstrap_95ci"] = _province_cluster_bootstrap_ci(y, oof_prob, oof_pred, groups)
            entry["bootstrap_95ci_cell_iid"] = _bootstrap_ci(y, oof_prob, oof_pred)
            entry["slice_error_analysis"] = _slice_error_analysis(meas, y, oof_prob, oof_pred)

        model_results[name] = entry
        oof_store[name] = {
            "oof_prob": oof_prob,
            "oof_prob_raw": oof_prob_raw,
            "oof_pred": oof_pred,
            "fold_ids": fold_ids,
            "thresholds": thresholds,
            "median_threshold": round(float(np.median(thresholds)), 4),
        }

    return {"cv_scheme": scheme_name, "folds": fold_info, "models": model_results}, oof_store


def _run_ablation_study(
    spec: dict,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    splitter,
) -> list[dict]:
    """Run 5-group feature ablation study under identical 5-fold StratifiedGroupKFold with inner Platt calibration."""
    spatial_geo_cols = ["center_lat", "center_lon", "is_jawa", "is_kota", "h3_area_km2"]
    bps_cols = [c for c in PREDICTOR_X_COLUMNS if c.startswith("bps_")]
    local_infra_pop_cols = [
        "has_bts",
        "bts_count",
        "bts_density_per_km2",
        "bts_per_1k_pop",
        "dist_nearest_bts_km",
        "lte_count",
        "nr_5g_count",
        "legacy_2g3g_count",
        "lte_plus_ratio",
        "operator_diversity",
        "population_total",
        "pop_density_per_km2",
    ]
    subsets = [
        ("spatial_geo_only", "Spatial / Geo Only", spatial_geo_cols),
        ("bps_macro_only", "BPS Macro Only", bps_cols + ["is_jawa", "is_kota"]),
        ("local_infra_pop_only", "Local Infra & Population Only", local_infra_pop_cols),
        ("geo_plus_bps_no_local", "Geo + BPS Macro (No Local Infra/Pop)", spatial_geo_cols + bps_cols),
        ("full_all_26_features", "Full All 26 Features", list(PREDICTOR_X_COLUMNS)),
    ]

    splits = list(splitter.split(X, y, groups))
    records = []
    for subset_key, label, cols in subsets:
        X_sub = X[cols]
        oof_prob = np.zeros(len(y), dtype=np.float64)
        oof_pred = np.zeros(len(y), dtype=int)
        for i, (tr_idx, val_idx) in enumerate(splits):
            out = _fit_predict_outer_fold(i, spec, X_sub, y, groups, tr_idx, val_idx)
            oof_prob[out["val_idx"]] = out["val_prob"]
            oof_pred[out["val_idx"]] = out["val_pred"]
        m = _compute_binary_metrics(y, oof_prob, oof_pred)
        records.append({
            "subset": subset_key,
            "label": label,
            "n_features": len(cols),
            "pr_auc": m["pr_auc"],
            "roc_auc": m["roc_auc"],
            "f1_pos": m["f1_pos"],
            "brier_score": m["brier_score"],
            "ece_10bin": m["ece_10bin"],
            "delta_pr_auc_vs_full": 0.0,
        })

    full_pr_auc = next(r["pr_auc"] for r in records if r["subset"] == "full_all_26_features")
    for r in records:
        r["delta_pr_auc_vs_full"] = round(float(r["pr_auc"] - full_pr_auc), 4)
    return records


def _extract_positive_shap(model, X_df: pd.DataFrame) -> tuple[np.ndarray, str]:
    explainer = shap.TreeExplainer(model)
    # RandomForest exact TreeSHAP over 300 depth-16 trees takes ~47m on 21k rows; approximate=True runs in ~10s.
    use_approx = isinstance(model, RandomForestClassifier)
    raw = explainer.shap_values(X_df, approximate=True) if use_approx else explainer.shap_values(X_df)
    if isinstance(raw, list):
        arr = np.asarray(raw[1] if len(raw) == 2 else raw[0], dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    assert arr.shape == (len(X_df), X_df.shape[1]), f"Unexpected SHAP shape {arr.shape}"
    assert np.isfinite(arr).all(), "Non-finite values in SHAP matrix"
    return arr, ("tree_path_dependent_approximate" if use_approx else "tree_path_dependent_exact")


def _build_shap_tables(
    model,
    meas: pd.DataFrame,
    oof_prob: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    X_df = meas[PREDICTOR_X_COLUMNS]
    shap_mat, shap_mode = _extract_positive_shap(model, X_df)

    rows = []
    for i, feat in enumerate(PREDICTOR_X_COLUMNS):
        sv = shap_mat[:, i]
        fv = X_df[feat].to_numpy(dtype=np.float64)
        corr = float(np.corrcoef(fv, sv)[0, 1]) if np.std(fv) > 0 and np.std(sv) > 0 else 0.0
        rows.append({
            "feature": feat,
            "mean_abs_shap": round(float(np.mean(np.abs(sv))), 6),
            "mean_shap": round(float(np.mean(sv)), 6),
            "std_shap": round(float(np.std(sv)), 6),
            "corr_with_feature": round(corr, 4),
            "direction": "positive" if corr >= 0 else "negative",
        })

    imp_df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.insert(0, "rank", np.arange(1, len(imp_df) + 1))

    shap_df = pd.DataFrame(shap_mat, columns=[f"shap_{c}" for c in PREDICTOR_X_COLUMNS])
    shap_df.insert(0, "h3_index", meas["h3_index"].to_numpy())
    shap_df.insert(1, "target_underperforming", meas["target_underperforming"].astype(int).to_numpy())
    shap_df.insert(2, "oof_prob", np.round(oof_prob, 6))
    return imp_df, shap_df, shap_mode


def _run_nowcasting(
    full: pd.DataFrame,
    raw_model,
    platt_model,
    threshold: float,
    model_name: str,
) -> tuple[pd.DataFrame, dict]:
    mnar = full.loc[full["is_populated_mnar"] == 1].copy().reset_index(drop=True)
    assert len(mnar) == 26768, f"Expected 26768 populated MNAR cells, got {len(mnar)}"

    prob_cal, prob_raw = _predict_calibrated(raw_model, platt_model, mnar[PREDICTOR_X_COLUMNS])
    pred = (prob_cal >= threshold).astype(int)

    keep_cols = [
        "h3_index", "adm1_pcode", "adm1_name", "adm2_pcode", "adm2_name",
        "pulau", "is_urban", "is_jawa", "is_kota", "population_total",
        "bts_count", "lte_count", "bts_density_per_km2", "pop_per_bts",
        "center_lat", "center_lon",
    ]
    out = mnar[keep_cols].copy()
    out["risk_prob_underperforming"] = np.round(prob_cal, 6)
    out["risk_prob_raw"] = np.round(prob_raw, 6)
    out["pred_underperforming"] = pred
    out["threshold_used"] = threshold
    out["model_name"] = model_name

    def _rollup(df: pd.DataFrame, group_cols: list[str]) -> list[dict]:
        work = df.copy()
        work["_pop_risk"] = np.where(work["pred_underperforming"] == 1, work["population_total"], 0.0)
        work["_exp_pop_risk"] = work["population_total"] * work["risk_prob_underperforming"]
        agg = work.groupby(group_cols, as_index=False).agg(
            mnar_cells=("h3_index", "count"),
            pred_underperforming_cells=("pred_underperforming", "sum"),
            population_total=("population_total", "sum"),
            population_at_risk=("_pop_risk", "sum"),
            expected_pop_at_risk=("_exp_pop_risk", "sum"),
            mean_risk_prob=("risk_prob_underperforming", "mean"),
            median_risk_prob=("risk_prob_underperforming", "median"),
        )
        agg["pct_cells_at_risk"] = np.round((agg["pred_underperforming_cells"] / agg["mnar_cells"]) * 100.0, 2)
        agg["pct_pop_at_risk"] = np.round(
            np.where(agg["population_total"] > 0, (agg["population_at_risk"] / agg["population_total"]) * 100.0, 0.0),
            2,
        )
        agg["pct_expected_pop_at_risk"] = np.round(
            np.where(agg["population_total"] > 0, (agg["expected_pop_at_risk"] / agg["population_total"]) * 100.0, 0.0),
            2,
        )
        agg["population_total"] = np.round(agg["population_total"], 1)
        agg["population_at_risk"] = np.round(agg["population_at_risk"], 1)
        agg["expected_pop_at_risk"] = np.round(agg["expected_pop_at_risk"], 1)
        agg["mean_risk_prob"] = np.round(agg["mean_risk_prob"], 4)
        agg["median_risk_prob"] = np.round(agg["median_risk_prob"], 4)
        return agg.sort_values("pct_cells_at_risk", ascending=False).to_dict(orient="records")

    pop_total = float(out["population_total"].sum())
    pop_risk_thresh = float(out.loc[out["pred_underperforming"] == 1, "population_total"].sum())
    exp_pop_series = out["population_total"] * out["risk_prob_underperforming"]
    pop_risk_expected = float(exp_pop_series.sum())
    pop_high_conf = float(out.loc[out["risk_prob_underperforming"] >= 0.70, "population_total"].sum())
    pop_mod_high = float(out.loc[out["risk_prob_underperforming"] >= 0.50, "population_total"].sum())

    # Province-cluster bootstrap 95% CI on expected calibrated population at risk across G provinces.
    prov_exp_pop = (
        out.assign(_exp_pop=exp_pop_series)
        .groupby("adm1_pcode", sort=True)["_exp_pop"]
        .sum()
        .to_numpy(dtype=np.float64)
    )
    g_clusters = len(prov_exp_pop)
    rng = np.random.default_rng(RANDOM_STATE)
    probs_uniform = np.full(g_clusters, 1.0 / g_clusters)
    boot_exp_pop = np.empty(BOOTSTRAP_ITERS, dtype=np.float64)
    for b in range(BOOTSTRAP_ITERS):
        counts = rng.multinomial(g_clusters, probs_uniform)
        boot_exp_pop[b] = float(np.dot(counts, prov_exp_pop))
    ci_lo, ci_hi = np.percentile(boot_exp_pop, [2.5, 97.5])

    summary = {
        "total_mnar_cells": int(len(out)),
        "pred_underperforming_cells": int(out["pred_underperforming"].sum()),
        "pct_cells_at_risk": round((int(out["pred_underperforming"].sum()) / len(out)) * 100.0, 2),
        "total_mnar_population": round(pop_total, 1),
        "population_at_risk_expected_calibrated": round(pop_risk_expected, 1),
        "pct_population_at_risk_expected_calibrated": round((pop_risk_expected / pop_total) * 100.0, 2) if pop_total > 0 else 0.0,
        "population_at_risk_province_ci95": [round(float(ci_lo), 1), round(float(ci_hi), 1)],
        "population_high_confidence_ge_070": round(pop_high_conf, 1),
        "population_moderate_high_ge_050": round(pop_mod_high, 1),
        "population_at_risk_threshold": round(pop_risk_thresh, 1),
        "population_at_risk": round(pop_risk_thresh, 1),
        "pct_population_at_risk": round((pop_risk_thresh / pop_total) * 100.0, 2) if pop_total > 0 else 0.0,
        "population_at_risk_note": (
            "population_at_risk_expected_calibrated (sum(population_total * calibrated risk_prob_underperforming)) is the primary estimator; "
            "population_at_risk is kept equal to population_at_risk_threshold (hard cutoff at tuned threshold) for schema continuity."
        ),
        "mean_risk_prob": round(float(out["risk_prob_underperforming"].mean()), 4),
        "median_risk_prob": round(float(out["risk_prob_underperforming"].median()), 4),
        "by_pulau": _rollup(out, ["pulau"]),
        "by_province": _rollup(out, ["adm1_pcode", "adm1_name"]),
    }
    return out, summary


def _validate_nowcasting_on_sparse_cells(
    mnar_df: pd.DataFrame,
    ookla_clean_path: Path = REFINED_DIR / "ookla_clean_refined.parquet",
) -> dict:
    """Validate calibrated MNAR predictions against held-out sparse Ookla cells (1 <= total_tests < 5)."""
    ookla = pd.read_parquet(
        ookla_clean_path,
        columns=["quadkey", "tile_x", "tile_y", "avg_d_mbps", "avg_lat_ms", "tests"],
    )
    uniq_tiles = ookla[["quadkey", "tile_x", "tile_y"]].drop_duplicates("quadkey")
    qk_to_h3 = dict(
        zip(
            uniq_tiles["quadkey"],
            (h3.latlng_to_cell(float(y), float(x), H3_RES) for y, x in zip(uniq_tiles["tile_y"], uniq_tiles["tile_x"])),
        )
    )
    ookla["h3_index"] = ookla["quadkey"].map(qk_to_h3)
    ookla["d_weighted"] = ookla["avg_d_mbps"] * ookla["tests"]
    ookla["l_weighted"] = ookla["avg_lat_ms"] * ookla["tests"]

    agg = ookla.groupby("h3_index", as_index=False).agg(
        d_weighted=("d_weighted", "sum"),
        l_weighted=("l_weighted", "sum"),
        total_tests=("tests", "sum"),
    )
    sparse = agg.loc[(agg["total_tests"] >= 1) & (agg["total_tests"] < 5)].copy()
    sparse["avg_d_mbps"] = sparse["d_weighted"] / sparse["total_tests"]
    sparse["avg_lat_ms"] = sparse["l_weighted"] / sparse["total_tests"]
    sparse["actual_underperforming"] = (
        (sparse["avg_d_mbps"] < UNDERPERFORMING_DOWNLOAD_MBPS)
        | (sparse["avg_lat_ms"] > UNDERPERFORMING_LATENCY_MS)
    ).astype(int)

    merged = mnar_df[
        ["h3_index", "risk_prob_underperforming", "risk_prob_raw", "pred_underperforming", "population_total"]
    ].merge(
        sparse[["h3_index", "total_tests", "avg_d_mbps", "avg_lat_ms", "actual_underperforming"]],
        on="h3_index",
        how="inner",
        validate="one_to_one",
    )

    y_sparse = merged["actual_underperforming"].to_numpy(dtype=int)
    p_cal = merged["risk_prob_underperforming"].to_numpy(dtype=np.float64)
    p_raw = merged["risk_prob_raw"].to_numpy(dtype=np.float64)
    pred_sparse = merged["pred_underperforming"].to_numpy(dtype=int)

    return {
        "n_sparse_ookla_cells_total": int(len(sparse)),
        "n_matched_mnar_cells": int(len(merged)),
        "actual_pos_count": int(y_sparse.sum()),
        "actual_pos_rate": round(float(y_sparse.mean()), 4) if len(y_sparse) > 0 else 0.0,
        "mean_pred_prob_calibrated": round(float(p_cal.mean()), 4) if len(p_cal) > 0 else 0.0,
        "mean_pred_prob_raw": round(float(p_raw.mean()), 4) if len(p_raw) > 0 else 0.0,
        "metrics_calibrated": _compute_binary_metrics(y_sparse, p_cal, pred_sparse),
        "calibration_raw": _compute_calibration_metrics(y_sparse, p_raw, n_bins=10),
        "calibration_calibrated": _compute_calibration_metrics(y_sparse, p_cal, n_bins=10),
        "note": (
            "Held-out empirical check on populated MNAR H3 cells with 1 <= total_tests < 5 in Ookla "
            "(excluded from >=5-test training/CV ground truth)."
        ),
    }


def _run_whatif_simulation(
    full: pd.DataFrame,
    raw_model,
    platt_model,
    threshold: float,
) -> tuple[pd.DataFrame, dict]:
    mnar_zero = (full["is_populated_mnar"] == 1) & (full["bts_count"] == 0)
    meas_deficit = (full["is_measured_ookla"] == 1) & (full["bts_count"] == 0) & (full["population_total"] >= 1000.0)
    target = full.loc[mnar_zero | meas_deficit].copy().reset_index(drop=True)
    assert int(target["lte_count"].sum()) == 0, "Expected zero baseline LTE count in bts_count==0 cohorts"

    target["cohort"] = np.where(
        target["is_measured_ookla"] == 1,
        "measured_bts0_pop1000",
        np.where(target["population_total"] >= 1000.0, "mnar_bts0_pop1000", "mnar_bts0_pop_lt1000"),
    )

    prob_base, _ = _predict_calibrated(raw_model, platt_model, target[PREDICTOR_X_COLUMNS])
    pred_base = (prob_base >= threshold).astype(int)

    sim = target[
        ["h3_index", "cohort", "adm1_pcode", "adm1_name", "adm2_pcode", "adm2_name", "pulau", "is_urban", "population_total"]
    ].copy()
    sim["is_high_risk_baseline"] = pred_base
    sim["prob_baseline"] = np.round(prob_base, 6)
    sim["pred_baseline"] = pred_base

    for n_added in (1, 3, 5):
        cf = target[PREDICTOR_X_COLUMNS].copy()
        cf["has_bts"] = 1.0
        cf["bts_count"] = float(n_added)
        cf["lte_count"] = float(n_added)
        cf["bts_density_per_km2"] = cf["bts_count"] / cf["h3_area_km2"]
        cf["bts_per_1k_pop"] = (cf["bts_count"] * 1000.0) / np.maximum(cf["population_total"], 1.0)
        cf["dist_nearest_bts_km"] = 0.0
        cf["lte_plus_ratio"] = 1.0
        cf["operator_diversity"] = float(min(n_added, 4))

        p_cf, _ = _predict_calibrated(raw_model, platt_model, cf[PREDICTOR_X_COLUMNS])
        sim[f"prob_plus{n_added}"] = np.round(p_cf, 6)
        sim[f"delta_plus{n_added}"] = np.round(p_cf - prob_base, 6)
        sim[f"pred_plus{n_added}"] = (p_cf >= threshold).astype(int)

    def _cohort_summary(sub: pd.DataFrame) -> dict:
        if len(sub) == 0:
            return {"n_cells": 0}
        n_base_pos = int(sub["pred_baseline"].sum())
        pop_base_pos = float(sub.loc[sub["pred_baseline"] == 1, "population_total"].sum())
        scenarios = {}
        for k in (1, 3, 5):
            n_k_pos = int(sub[f"pred_plus{k}"].sum())
            pop_k_pos = float(sub.loc[sub[f"pred_plus{k}"] == 1, "population_total"].sum())
            scenarios[f"plus_{k}_bts"] = {
                "mean_prob": round(float(sub[f"prob_plus{k}"].mean()), 4),
                "mean_delta": round(float(sub[f"delta_plus{k}"].mean()), 4),
                "pred_underperforming_cells": n_k_pos,
                "cells_rescued": int(n_base_pos - n_k_pos),
                "pct_at_risk_rescued": round(((n_base_pos - n_k_pos) / n_base_pos) * 100.0, 2) if n_base_pos > 0 else 0.0,
                "population_rescued": round(pop_base_pos - pop_k_pos, 1),
            }
        return {
            "n_cells": int(len(sub)),
            "total_population": round(float(sub["population_total"].sum()), 1),
            "baseline_mean_prob": round(float(sub["prob_baseline"].mean()), 4),
            "baseline_pred_underperforming_cells": n_base_pos,
            "baseline_population_at_risk": round(pop_base_pos, 1),
            "scenarios": scenarios,
        }

    cohorts = {
        "mnar_bts0_pop1000": sim.loc[sim["cohort"] == "mnar_bts0_pop1000"],
        "mnar_bts0_pop1000_high_risk": sim.loc[(sim["cohort"] == "mnar_bts0_pop1000") & (sim["is_high_risk_baseline"] == 1)],
        "mnar_bts0_all": sim.loc[sim["cohort"].isin(["mnar_bts0_pop1000", "mnar_bts0_pop_lt1000"])],
        "measured_bts0_pop1000": sim.loc[sim["cohort"] == "measured_bts0_pop1000"],
        "measured_bts0_pop1000_high_risk": sim.loc[(sim["cohort"] == "measured_bts0_pop1000") & (sim["is_high_risk_baseline"] == 1)],
        "combined_bts0_pop1000_high_risk": sim.loc[
            sim["cohort"].isin(["mnar_bts0_pop1000", "measured_bts0_pop1000"]) & (sim["is_high_risk_baseline"] == 1)
        ],
    }
    whatif_summary = {name: _cohort_summary(sub) for name, sub in cohorts.items()}
    whatif_summary["methodology_note"] = (
        "Associational counterfactual sensitivity analysis (non-causal): perturbs local BTS features "
        "(has_bts, bts_count, lte_count, bts_density_per_km2, bts_per_1k_pop, dist_nearest_bts_km, "
        "lte_plus_ratio, operator_diversity) on zero-BTS cells and scores calibrated probabilities; "
        "does not identify causal treatment effects of physical tower deployment."
    )
    return sim, whatif_summary


def run_classification_pipeline(
    produced_dir: Path = PRODUCED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Run spatial-CV classification, Platt calibration, ablation, SHAP attribution, MNAR nowcasting, and What-If planning."""
    t_start = time.perf_counter()
    assert importlib.util.find_spec("duckdb") is None, "DuckDB is strictly forbidden"
    assert importlib.util.find_spec("polars") is None, "Polars is strictly forbidden"
    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X), "Leakage column found in PREDICTOR_X_COLUMNS"

    produced_dir.mkdir(parents=True, exist_ok=True)
    meas = pd.read_parquet(produced_dir / "dataset_h3_measured.parquet")
    full = pd.read_parquet(produced_dir / "dataset_h3_full.parquet")

    assert len(PREDICTOR_X_COLUMNS) == 26, f"Expected 26 predictors, got {len(PREDICTOR_X_COLUMNS)}"
    assert int(meas[PREDICTOR_X_COLUMNS].isna().sum().sum()) == 0, "NaNs found in measured predictors"
    assert int(full[PREDICTOR_X_COLUMNS].isna().sum().sum()) == 0, "NaNs found in full predictors"

    X = meas[PREDICTOR_X_COLUMNS].copy()
    y = meas["target_underperforming"].astype(int).to_numpy()
    groups = meas["adm1_pcode"].astype(str).to_numpy()
    specs = _build_model_specs()
    primary_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    primary_report, primary_oof = _evaluate_cv_scheme(
        "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        primary_splitter,
        X, y, groups, meas, specs,
        with_ci_and_slices=True,
    )
    secondary_report, _ = _evaluate_cv_scheme(
        "GroupKFold(n_splits=5)",
        GroupKFold(n_splits=5),
        X, y, groups, meas, specs,
        with_ci_and_slices=False,
    )

    tree_candidates = ("lgbm_balanced", "rf_balanced")
    best_name = max(
        tree_candidates,
        key=lambda m: (
            primary_report["models"][m]["oof_metrics"]["pr_auc"],
            primary_report["models"][m]["oof_metrics"]["f1_pos"],
        ),
    )
    best_thresh = primary_report["models"][best_name]["median_threshold"]

    ablation_records = _run_ablation_study(specs[best_name], X, y, groups, primary_splitter)

    t_refit0 = time.perf_counter()
    # Fit raw tree model for shap.TreeExplainer (never wrap TreeExplainer in a calibrated wrapper).
    best_model = clone(specs[best_name]["estimator"]).fit(X, y)
    best_platt = LogisticRegression(C=1e6, random_state=RANDOM_STATE).fit(
        _safe_logit(primary_oof[best_name]["oof_prob_raw"]).reshape(-1, 1),
        y,
    )
    refit_sec = time.perf_counter() - t_refit0

    oof_df = meas[
        ["h3_index", "adm1_pcode", "adm1_name", "adm2_pcode", "adm2_name", "pulau", "is_urban", "target_underperforming"]
    ].copy()
    oof_df["target_underperforming"] = oof_df["target_underperforming"].astype(int)
    oof_df["cv_fold"] = primary_oof[best_name]["fold_ids"]
    oof_df["best_model_name"] = best_name
    oof_df["tuned_threshold"] = [primary_oof[best_name]["thresholds"][f] for f in oof_df["cv_fold"]]
    oof_df["oof_prob"] = np.round(primary_oof[best_name]["oof_prob"], 6)
    oof_df["oof_prob_raw"] = np.round(primary_oof[best_name]["oof_prob_raw"], 6)
    oof_df["oof_pred"] = primary_oof[best_name]["oof_pred"]
    for m_name, m_oof in primary_oof.items():
        oof_df[f"oof_prob_{m_name}"] = np.round(m_oof["oof_prob"], 6)
        oof_df[f"oof_pred_{m_name}"] = m_oof["oof_pred"]

    t_shap0 = time.perf_counter()
    shap_imp_df, shap_vals_df, shap_mode = _build_shap_tables(best_model, meas, primary_oof[best_name]["oof_prob"])
    shap_sec = time.perf_counter() - t_shap0

    mnar_df, mnar_summary = _run_nowcasting(full, best_model, best_platt, best_thresh, best_name)
    mnar_summary["sparse_lt5_validation"] = _validate_nowcasting_on_sparse_cells(mnar_df)
    whatif_df, whatif_summary = _run_whatif_simulation(full, best_model, best_platt, best_thresh)

    oof_df.to_parquet(produced_dir / "classification_h3_predictions.parquet", engine="pyarrow", index=False)
    oof_df.to_csv(produced_dir / "classification_h3_predictions.csv", index=False)
    mnar_df.to_parquet(produced_dir / "nowcasting_mnar_predictions.parquet", engine="pyarrow", index=False)
    mnar_df.to_csv(produced_dir / "nowcasting_mnar_predictions.csv", index=False)
    shap_imp_df.to_csv(produced_dir / "shap_feature_importance.csv", index=False)
    shap_vals_df.to_parquet(produced_dir / "shap_values_measured.parquet", engine="pyarrow", index=False)
    whatif_df.to_csv(produced_dir / "whatif_simulation.csv", index=False)

    cv_comparison = []
    for m_name, spec in specs.items():
        p_m = primary_report["models"][m_name]["oof_metrics"]
        s_m = secondary_report["models"][m_name]["oof_metrics"]
        cv_comparison.append({
            "model": m_name,
            "label": spec["label"],
            "sgkf_pr_auc": p_m["pr_auc"],
            "gkf_pr_auc": s_m["pr_auc"],
            "sgkf_roc_auc": p_m["roc_auc"],
            "gkf_roc_auc": s_m["roc_auc"],
            "sgkf_f1_pos": p_m["f1_pos"],
            "gkf_f1_pos": s_m["f1_pos"],
            "sgkf_f1_macro": p_m["f1_macro"],
            "gkf_f1_macro": s_m["f1_macro"],
            "sgkf_brier_score": p_m["brier_score"],
            "sgkf_ece_10bin": p_m["ece_10bin"],
        })

    total_sec = time.perf_counter() - t_start
    metrics_report = {
        "dataset": {
            "measured_rows": int(len(meas)),
            "measured_pos": int(y.sum()),
            "measured_pos_rate": round(float(y.mean()), 4),
            "full_rows": int(len(full)),
            "mnar_rows": int(len(mnar_df)),
            "n_features": len(PREDICTOR_X_COLUMNS),
            "n_provinces": int(meas["adm1_pcode"].nunique()),
            "predictor_columns": list(PREDICTOR_X_COLUMNS),
        },
        "primary_cv": primary_report,
        "secondary_cv_groupkfold": secondary_report,
        "cv_benchmark_comparison": cv_comparison,
        "ablation_study": ablation_records,
        "best_model": {
            "name": best_name,
            "label": specs[best_name]["label"],
            "selection_criterion": "primary OOF PR-AUC (tie-break F1_pos) among tree candidates",
            "median_threshold": best_thresh,
            "platt_coef": round(float(best_platt.coef_[0][0]), 6),
            "platt_intercept": round(float(best_platt.intercept_[0]), 6),
            "refit_time_sec": round(float(refit_sec), 2),
        },
        "shap": {
            "mode": shap_mode,
            "compute_time_sec": round(float(shap_sec), 2),
            "top_10_features": shap_imp_df.head(10).to_dict(orient="records"),
        },
        "nowcasting_mnar": mnar_summary,
        "whatif_simulation": whatif_summary,
        "total_pipeline_time_sec": round(float(total_sec), 2),
    }
    (produced_dir / "classification_metrics.json").write_text(
        json.dumps(metrics_report, indent=2),
        encoding="utf-8",
    )
    return oof_df, mnar_df, shap_imp_df, whatif_df, metrics_report


if __name__ == "__main__":
    _, _, _, _, report = run_classification_pipeline()
    summary = {
        "total_pipeline_time_sec": report["total_pipeline_time_sec"],
        "best_model": report["best_model"],
        "models_primary": {
            k: {
                "oof": v["oof_metrics"],
                "calibration_raw": {
                    ck: cv for ck, cv in v["calibration_raw"].items() if ck != "reliability_curve"
                },
                "calibration_calibrated": {
                    ck: cv for ck, cv in v["calibration_calibrated"].items() if ck != "reliability_curve"
                },
                "ci95_province": v["bootstrap_95ci"],
                "ci95_cell_iid": v["bootstrap_95ci_cell_iid"],
                "wall_sec": v["timing_sec"]["wall_clock_cv"],
                "median_threshold": v["median_threshold"],
            }
            for k, v in report["primary_cv"]["models"].items()
        },
        "cv_benchmark_comparison": report["cv_benchmark_comparison"],
        "ablation_study": report["ablation_study"],
        "shap_top10": report["shap"]["top_10_features"],
        "nowcasting_mnar_summary": {
            k: v for k, v in report["nowcasting_mnar"].items() if k not in ("by_province",)
        },
        "whatif_simulation": report["whatif_simulation"],
    }
    print(json.dumps(summary, indent=2))
