import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from src.config import (
    CLUSTERING_FEATURES,
    LAYER1_MAX_LATENCY_MS,
    LEAKAGE_FORBIDDEN_IN_X,
    PANDERA_REQUIRED_14_COLS,
    PREDICTOR_X_COLUMNS,
    SQLITE_PATH,
)

MEASURED_H3_SCHEMA = pa.DataFrameSchema(
    columns={
        "h3_index": pa.Column(str, nullable=False, unique=True),
        "adm1_pcode": pa.Column(str, pa.Check.str_matches(r"^ID\d{2}$"), nullable=False),
        "adm2_pcode": pa.Column(str, pa.Check.str_matches(r"^ID\d{4}$"), nullable=False),
        "avg_d_mbps": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "avg_u_mbps": pa.Column(float, pa.Check.gt(0.0), nullable=False),
        "avg_lat_ms": pa.Column(
            float,
            [pa.Check.gt(0.0), pa.Check.le(LAYER1_MAX_LATENCY_MS)],
            nullable=False,
        ),
        "bts_count": pa.Column(int, pa.Check.ge(0), nullable=False),
        "bts_density_per_km2": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "lte_plus_ratio": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "operator_diversity": pa.Column(int, pa.Check.ge(0), nullable=False),
        "population_total": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "pop_per_bts": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "is_anomaly": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "target_underperforming": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    strict=False,
)

REQUIRED_SQLITE_INDEXES = {
    "dataset_h3_full": {"idx_h3_full_index", "idx_h3_full_adm1", "idx_h3_full_adm2"},
    "dataset_h3_measured": {"idx_h3_meas_index", "idx_h3_meas_adm1", "idx_h3_meas_adm2"},
    "dataset_kabkota_final": {"idx_kab_adm2", "idx_kab_adm1"},
    "anomali_jaringan_audit": {"idx_anom_h3", "idx_anom_adm1", "idx_anom_adm2"},
}


def validate_measured_schema(h3_measured: pd.DataFrame) -> pd.DataFrame:
    """Validate the 14-column Pandera contract on dataset_h3_measured."""
    assert set(MEASURED_H3_SCHEMA.columns.keys()) == set(PANDERA_REQUIRED_14_COLS)
    return MEASURED_H3_SCHEMA.validate(h3_measured, lazy=True)


def validate_sqlite_dw(sqlite_path: Path = SQLITE_PATH) -> dict:
    """Verify SQLite integrity_check, produced tables, and required indexes."""
    conn = sqlite3.connect(sqlite_path)
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        assert integrity == "ok", f"SQLite integrity check failed: {integrity}"

        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected_tables = set(REQUIRED_SQLITE_INDEXES.keys())
        missing_tables = expected_tables - tables
        assert not missing_tables, f"Missing SQLite tables: {missing_tables}"

        indexes_by_table = {}
        for tbl, req_idx in REQUIRED_SQLITE_INDEXES.items():
            found = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name=?",
                    (tbl,),
                ).fetchall()
            }
            missing_idx = req_idx - found
            assert not missing_idx, f"Missing indexes on {tbl}: {missing_idx}"
            indexes_by_table[tbl] = sorted(found)

        return {"integrity_check": integrity, "tables": sorted(tables), "indexes": indexes_by_table}
    finally:
        conn.close()


def validate_all(
    h3_full: pd.DataFrame,
    h3_measured: pd.DataFrame,
    h3_scaled: pd.DataFrame,
    kabkota: pd.DataFrame,
    anomaly_audit: pd.DataFrame,
    sqlite_path: Path = SQLITE_PATH,
) -> dict:
    """Run Pandera contract, MNAR preservation, anti-leakage, Kab/Kota, and SQLite assertions."""
    validate_measured_schema(h3_measured)

    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)
    assert {"iforest_score", "lof_score"}.issubset(LEAKAGE_FORBIDDEN_IN_X)
    assert len(PREDICTOR_X_COLUMNS) == 26, f"Expected 26 PREDICTOR_X_COLUMNS, got {len(PREDICTOR_X_COLUMNS)}"
    x_cols_scaled = [f"x_{c}" for c in PREDICTOR_X_COLUMNS]
    leak_prefixed = {f"x_{c}" for c in LEAKAGE_FORBIDDEN_IN_X}
    assert set(h3_scaled.columns).isdisjoint(leak_prefixed), "Forbidden leakage column found in scaled X"

    for df_name, frame, cols in (
        ("h3_full", h3_full, PREDICTOR_X_COLUMNS),
        ("h3_measured", h3_measured, PREDICTOR_X_COLUMNS),
        ("h3_scaled", h3_scaled, x_cols_scaled),
    ):
        null_cnt = int(frame[cols].isna().sum().sum())
        assert null_cnt == 0, f"{df_name} has {null_cnt} NaNs in predictor columns"

    clust_cols = [c for c in h3_scaled.columns if c.startswith("clust_")]
    assert len(clust_cols) == 8, f"Expected 8 clust_* columns, got {len(clust_cols)}"
    assert set(clust_cols) == {f"clust_{c}" for c in CLUSTERING_FEATURES}
    meas_mask_scaled = h3_scaled["is_measured_ookla"] == 1
    assert int(h3_scaled.loc[meas_mask_scaled, clust_cols].isna().sum().sum()) == 0

    assert np.isfinite(h3_measured["iforest_score"]).all(), "Non-finite iforest_score in h3_measured"
    assert np.isfinite(h3_measured["lof_score"]).all(), "Non-finite lof_score in h3_measured"
    assert np.isfinite(h3_full["dist_nearest_bts_km"]).all() and (h3_full["dist_nearest_bts_km"] >= 0.0).all()
    assert (h3_full.loc[h3_full["bts_count"] == 0, "pop_per_bts"] == 0.0).all()

    mnar_mask = h3_full["is_populated_mnar"] == 1
    mnar_count = int(mnar_mask.sum())
    assert mnar_count > 0, "MNAR populated unmeasured cells were dropped"
    assert (h3_full.loc[mnar_mask, "is_measured_ookla"] == 0).all()
    for col in ("avg_d_mbps", "avg_u_mbps", "avg_lat_ms", "target_underperforming"):
        assert h3_full.loc[mnar_mask, col].isna().all(), f"MNAR cells must keep {col} as NaN"
    assert len(h3_measured) == int((h3_full["is_measured_ookla"] == 1).sum())

    assert len(kabkota) == 514, f"Expected 514 Kab/Kota rows, got {len(kabkota)}"
    assert kabkota["adm2_pcode"].is_unique
    assert kabkota["adm1_pcode"].nunique() == 34
    assert h3_full["adm1_pcode"].nunique() == 34
    assert int(kabkota.loc[kabkota["adm2_pcode"] == "ID6302", "is_kota"].iloc[0]) == 0

    assert len(anomaly_audit) == int((h3_measured["is_anomaly"] == 1).sum())
    assert set(anomaly_audit["h3_index"]) == set(
        h3_measured.loc[h3_measured["is_anomaly"] == 1, "h3_index"]
    )
    assert int(kabkota["anomaly_consensus_count"].sum()) == len(anomaly_audit)

    sqlite_audit = validate_sqlite_dw(sqlite_path)
    return {
        "pandera_14_col_valid": True,
        "predictor_x_count": len(PREDICTOR_X_COLUMNS),
        "mnar_populated_cells_preserved": mnar_count,
        "kabkota_rows": len(kabkota),
        "provinces_count": int(kabkota["adm1_pcode"].nunique()),
        "anomaly_audit_parity": len(anomaly_audit),
        "sqlite": sqlite_audit,
    }
