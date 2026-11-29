import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTERING_FEATURES,
    LAYER2_CONTAMINATION,
    LEAKAGE_FORBIDDEN_IN_X,
    PREDICTOR_X_COLUMNS,
    PRODUCED_DIR,
    RANDOM_STATE,
    UNDERPERFORMING_DOWNLOAD_MBPS,
    UNDERPERFORMING_LATENCY_MS,
)

LAYER2_OUTLIER_FEATURES = [
    "avg_d_mbps",
    "avg_u_mbps",
    "avg_lat_ms",
    "bts_density_per_km2",
    "lte_plus_ratio",
    "population_total",
]

AUDIT_EXPORT_COLUMNS = [
    "h3_index",
    "adm1_pcode",
    "adm1_name",
    "adm2_pcode",
    "adm2_name",
    "pulau",
    "is_urban",
    "avg_d_mbps",
    "avg_u_mbps",
    "avg_lat_ms",
    "total_tests",
    "bts_count",
    "bts_density_per_km2",
    "lte_plus_ratio",
    "population_total",
    "pop_per_bts",
    "target_underperforming",
    "flag_iforest",
    "flag_lof",
    "is_anomaly_consensus",
    "anomaly_category",
    "iforest_score",
    "lof_score",
]


def _is_binary_01(series: pd.Series) -> bool:
    s = series.dropna()
    return len(s) > 0 and set(s.astype(float).unique()).issubset({0.0, 1.0})


def _select_log1p_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    selected = []
    for col in cols:
        if _is_binary_01(df[col]):
            continue
        s = df[col].dropna()
        if len(s) > 0 and s.min() >= 0.0 and float(s.skew()) > 1.0:
            selected.append(col)
    return selected


def _fit_transform_log1p_robust(
    fit_df: pd.DataFrame,
    cols: list[str],
    transform_df: pd.DataFrame | None = None,
    standardize_continuous: bool = False,
) -> tuple[pd.DataFrame, dict]:
    target_df = fit_df if transform_df is None else transform_df
    binary_cols = [col for col in cols if _is_binary_01(fit_df[col])]
    cont_cols = [col for col in cols if col not in binary_cols]
    log_cols = _select_log1p_cols(fit_df, cont_cols)

    fit_work = fit_df[cols].astype(float).copy()
    trans_work = target_df[cols].astype(float).copy()
    for col in log_cols:
        fit_work[col] = np.log1p(fit_work[col])
        trans_work[col] = np.log1p(trans_work[col])

    fit_scaled = fit_work.copy()
    trans_scaled = trans_work.copy()

    col_meta: dict[str, dict] = {}
    for col in binary_cols:
        # Preserve binary {0, 1} indicators untouched without log1p or std scaling.
        col_meta[col] = {
            "scaler_method": "binary_passthrough",
            "scaler_center": 0.0,
            "scaler_scale": 1.0,
        }

    for col in cont_cols:
        col_fit = fit_work[col].to_numpy()
        center = float(np.median(col_fit))
        q25, q75 = np.percentile(col_fit, [25.0, 75.0])
        iqr = float(q75 - q25)
        if iqr <= 1e-12:
            std_val = float(np.std(col_fit))
            scale = std_val if std_val > 1e-12 else 1.0
            method = "std_fallback_zero_iqr"
        else:
            scale = iqr
            method = "robust_iqr"
        fit_scaled[col] = (fit_work[col] - center) / scale
        trans_scaled[col] = (trans_work[col] - center) / scale
        col_meta[col] = {
            "scaler_method": method,
            "scaler_center": round(center, 6),
            "scaler_scale": round(scale, 6),
        }

    if standardize_continuous and cont_cols:
        std_scaler = StandardScaler()
        fit_scaled[cont_cols] = std_scaler.fit_transform(fit_scaled[cont_cols].to_numpy())
        trans_scaled[cont_cols] = std_scaler.transform(trans_scaled[cont_cols].to_numpy())

    scaled_df = fit_scaled if transform_df is None else trans_scaled
    stats = {}
    for col in cols:
        meta = col_meta[col]
        is_post_std = bool(standardize_continuous and col in cont_cols)
        stats[col] = {
            "log1p_applied": col in log_cols,
            "skew_before": round(float(fit_df[col].skew()), 4),
            "skew_after": round(float(fit_scaled[col].skew()), 4),
            "scaler_method": meta["scaler_method"],
            "scaler_center": meta["scaler_center"],
            "scaler_scale": meta["scaler_scale"],
            "standardized_post_robust": is_post_std,
            "scaled_std": round(float(np.std(fit_scaled[col].to_numpy())), 6),
        }
    return scaled_df, {
        "log1p_columns": log_cols,
        "binary_columns": binary_cols,
        "standardize_continuous": standardize_continuous,
        "features": stats,
    }


def _classify_anomaly_category(df: pd.DataFrame) -> pd.Series:
    cond_congested = ((df["is_urban"] == 1) | (df["bts_count"] >= 5)) & (
        (df["avg_d_mbps"] < UNDERPERFORMING_DOWNLOAD_MBPS) | (df["avg_lat_ms"] > UNDERPERFORMING_LATENCY_MS)
    )
    cond_isolated_fast = (df["avg_d_mbps"] >= 60.0) & ((df["bts_count"] <= 2) | (df["population_total"] < 2000.0))
    cond_extreme_lat = df["avg_lat_ms"] > UNDERPERFORMING_LATENCY_MS
    return pd.Series(
        np.select(
            [cond_congested, cond_isolated_fast, cond_extreme_lat],
            ["congested_urban", "isolated_high_speed", "extreme_latency"],
            default="other_multivariate",
        ),
        index=df.index,
    )


def run_layer2_and_scaling(
    h3_full: pd.DataFrame,
    h3_measured: pd.DataFrame,
    kabkota: pd.DataFrame,
    produced_dir: Path = PRODUCED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Detect Layer 2 consensus anomalies without dropping rows and build scaled ML matrices."""
    produced_dir.mkdir(parents=True, exist_ok=True)
    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)

    meas = h3_measured.copy().reset_index(drop=True)
    full = h3_full.copy().reset_index(drop=True)
    kab = kabkota.copy().reset_index(drop=True)

    l2_scaled_df, l2_meta = _fit_transform_log1p_robust(
        meas, LAYER2_OUTLIER_FEATURES, standardize_continuous=True
    )
    X_l2 = l2_scaled_df.to_numpy()
    l2_pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_l2)
    l2_pca_explained_variance = [round(float(v), 6) for v in l2_pca.explained_variance_ratio_]

    sweep_audit = []
    primary_iforest = None
    primary_lof = None
    primary_if_score = None
    primary_lof_score = None

    for cont in (0.01, 0.03, 0.05):
        iso = IsolationForest(
            contamination=cont,
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        lof = LocalOutlierFactor(contamination=cont, n_neighbors=20, n_jobs=-1)
        f_if = (iso.fit_predict(X_l2) == -1).astype(int)
        f_lof = (lof.fit_predict(X_l2) == -1).astype(int)
        cons = (f_if & f_lof).astype(int)
        union_cnt = int((f_if | f_lof).sum())
        sweep_audit.append(
            {
                "contamination": cont,
                "iforest_count": int(f_if.sum()),
                "lof_count": int(f_lof.sum()),
                "consensus_count": int(cons.sum()),
                "consensus_pct_of_measured": round((int(cons.sum()) / len(meas)) * 100.0, 4),
                "jaccard": round(int(cons.sum()) / union_cnt, 4) if union_cnt else 0.0,
            }
        )
        if np.isclose(cont, LAYER2_CONTAMINATION):
            primary_iforest = f_if
            primary_lof = f_lof
            primary_if_score = iso.decision_function(X_l2)
            primary_lof_score = lof.negative_outlier_factor_

    meas["flag_iforest"] = primary_iforest
    meas["flag_lof"] = primary_lof
    meas["is_anomaly_consensus"] = (meas["flag_iforest"] & meas["flag_lof"]).astype(int)
    meas["is_anomaly"] = meas["is_anomaly_consensus"]
    meas["iforest_score"] = primary_if_score.astype(float)
    meas["lof_score"] = primary_lof_score.astype(float)

    # Export consensus anomalies to separate audit table without dropping any rows from measured/full.
    anomaly_rows = meas.loc[meas["is_anomaly_consensus"] == 1].copy()
    anomaly_rows["anomaly_category"] = _classify_anomaly_category(anomaly_rows)
    anomaly_audit_df = (
        anomaly_rows[AUDIT_EXPORT_COLUMNS]
        .sort_values(["iforest_score", "h3_index"], ascending=[True, True])
        .reset_index(drop=True)
    )
    anomaly_audit_df.to_csv(produced_dir / "anomali_jaringan_audit.csv", index=False)

    flag_cols = ["h3_index", "flag_iforest", "flag_lof", "is_anomaly_consensus", "is_anomaly"]
    score_cols = ["iforest_score", "lof_score"]
    full = full.drop(columns=[c for c in [*flag_cols[1:], *score_cols] if c in full.columns])
    full = full.merge(meas[[*flag_cols, *score_cols]], on="h3_index", how="left", validate="one_to_one")
    for col in flag_cols[1:]:
        full[col] = full[col].fillna(0).astype(int)

    kab_anom = (
        meas.groupby("adm2_pcode", as_index=False)["is_anomaly_consensus"]
        .sum()
        .rename(columns={"is_anomaly_consensus": "anomaly_consensus_count"})
    )
    kab = kab.drop(columns=[c for c in ("anomaly_consensus_count",) if c in kab.columns])
    kab = kab.merge(kab_anom, on="adm2_pcode", how="left", validate="one_to_one")
    kab["anomaly_consensus_count"] = kab["anomaly_consensus_count"].fillna(0).astype(int)

    # Fit X scaler on measured rows only and transform all rows so MNAR cells stay free of leakage and NaNs.
    x_scaled_df, x_meta = _fit_transform_log1p_robust(
        meas, PREDICTOR_X_COLUMNS, transform_df=full, standardize_continuous=False
    )
    x_scaled_df = x_scaled_df.add_prefix("x_")

    clust_scaled_meas, clust_meta = _fit_transform_log1p_robust(
        meas, CLUSTERING_FEATURES, standardize_continuous=True
    )
    clust_scaled_meas = clust_scaled_meas.add_prefix("clust_")
    clust_scaled_meas["h3_index"] = meas["h3_index"].values

    scaled_base = full[
        ["h3_index", "adm1_pcode", "adm2_pcode", "is_measured_ookla", "target_underperforming", "is_anomaly"]
    ].copy()
    scaled_df = pd.concat([scaled_base, x_scaled_df], axis=1)
    scaled_df = scaled_df.merge(clust_scaled_meas, on="h3_index", how="left", validate="one_to_one")

    assert int(scaled_df[list(x_scaled_df.columns)].isna().sum().sum()) == 0, "NaNs in scaled predictor X"
    assert int(
        scaled_df.loc[scaled_df["is_measured_ookla"] == 1, list(clust_scaled_meas.columns[:-1])].isna().sum().sum()
    ) == 0, "NaNs in scaled clustering features on measured rows"

    manifest = {
        "row_counts": {
            "dataset_h3_full": int(len(full)),
            "dataset_h3_measured": int(len(meas)),
            "dataset_h3_scaled": int(len(scaled_df)),
            "anomali_jaringan_audit": int(len(anomaly_audit_df)),
        },
        "feature_groups": {
            "predictor_x_raw": list(PREDICTOR_X_COLUMNS),
            "predictor_x_scaled": list(x_scaled_df.columns),
            "clustering_raw": list(CLUSTERING_FEATURES),
            "clustering_scaled": [f"clust_{c}" for c in CLUSTERING_FEATURES],
            "layer2_outlier_features": LAYER2_OUTLIER_FEATURES,
            "leakage_forbidden_in_x": sorted(LEAKAGE_FORBIDDEN_IN_X),
        },
        "transformations": {
            "x_features": x_meta,
            "clustering_features": clust_meta,
            "layer2_features": l2_meta,
        },
    }
    (produced_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    category_counts = anomaly_audit_df["anomaly_category"].value_counts().to_dict()
    iforest_threshold = float(np.max(primary_if_score[primary_iforest == 1])) if np.any(primary_iforest == 1) else None
    lof_threshold = float(np.max(primary_lof_score[primary_lof == 1])) if np.any(primary_lof == 1) else None
    quadrant_counts = {
        "normal_both": int(((primary_iforest == 0) & (primary_lof == 0)).sum()),
        "iforest_only": int(((primary_iforest == 1) & (primary_lof == 0)).sum()),
        "lof_only": int(((primary_iforest == 0) & (primary_lof == 1)).sum()),
        "consensus_both": int(((primary_iforest == 1) & (primary_lof == 1)).sum()),
    }
    audit = {
        "layer2_contamination_primary": LAYER2_CONTAMINATION,
        "sensitivity_sweep": sweep_audit,
        "primary_iforest_count": int(meas["flag_iforest"].sum()),
        "primary_lof_count": int(meas["flag_lof"].sum()),
        "consensus_anomaly_count": int(len(anomaly_audit_df)),
        "iforest_decision_threshold": iforest_threshold,
        "lof_decision_threshold": lof_threshold,
        "quadrant_counts": quadrant_counts,
        "l2_pca_explained_variance": l2_pca_explained_variance,
        "anomaly_category_counts": {str(k): int(v) for k, v in category_counts.items()},
        "kabkota_with_anomalies": int((kab["anomaly_consensus_count"] > 0).sum()),
    }
    return full, meas, scaled_df, kab, anomaly_audit_df, audit
