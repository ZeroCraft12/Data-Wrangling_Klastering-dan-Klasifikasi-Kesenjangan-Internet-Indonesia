import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pandera.errors
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CLUSTERING_FEATURES,
    LEAKAGE_FORBIDDEN_IN_X,
    OOKLA_MIN_TOTAL_TESTS,
    PANDERA_REQUIRED_14_COLS,
    PREDICTOR_X_COLUMNS,
    PRODUCED_DIR,
    RAW_DIR,
    SQLITE_PATH,
)
from src.validation import REQUIRED_SQLITE_INDEXES, validate_measured_schema, validate_sqlite_dw


def test_raw_data_untouched_and_no_forbidden_engines() -> None:
    assert importlib.util.find_spec("duckdb") is None, "DuckDB is strictly forbidden"
    assert importlib.util.find_spec("polars") is None, "Polars is strictly forbidden"
    raw_actual = PROJECT_ROOT / "raw_data"
    raw_files = [p for p in raw_actual.rglob("*") if p.is_file()]
    assert len(raw_files) == 57, f"Expected 57 raw files (56 data + sumber_data_raw.txt), got {len(raw_files)}"
    assert (RAW_DIR / "sumber_data_raw.txt").is_file()


def test_pandera_14_col_contract_and_negative_rejection() -> None:
    measured = pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet")
    assert set(PANDERA_REQUIRED_14_COLS).issubset(set(measured.columns))
    validated = validate_measured_schema(measured)
    assert len(validated) == len(measured)

    bad = measured.head(5).copy()
    bad.loc[0, "avg_d_mbps"] = -1.0
    with pytest.raises(pandera.errors.SchemaErrors):
        validate_measured_schema(bad)


def test_mnar_preservation_and_a3_gating() -> None:
    full = pd.read_parquet(PRODUCED_DIR / "dataset_h3_full.parquet")
    measured = pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet")

    assert (measured["total_tests"] >= OOKLA_MIN_TOTAL_TESTS).all()
    assert len(measured) == int((full["is_measured_ookla"] == 1).sum())

    mnar = full.loc[full["is_populated_mnar"] == 1]
    assert len(mnar) > 0
    assert (mnar["population_total"] > 0).all()
    assert (mnar["is_measured_ookla"] == 0).all()
    for col in ("avg_d_mbps", "avg_u_mbps", "avg_lat_ms", "speed_per_bts", "target_underperforming"):
        assert mnar[col].isna().all(), f"MNAR cells must preserve {col} as NaN"

    report = json.loads((PRODUCED_DIR / "pipeline_audit_report.json").read_text(encoding="utf-8"))
    assert report["stage2_4_spatial_h3"]["ookla_h3"]["lt5_tests_masked_h3_cells"] > 0
    assert report["stage2_4_spatial_h3"]["spatial_join"]["coastal_nearest_assigned_count"] > 0


def test_kabkota_514_and_34_provinces() -> None:
    kab = pd.read_parquet(PRODUCED_DIR / "dataset_kabkota_final.parquet")
    kab_csv = pd.read_csv(PRODUCED_DIR / "dataset_kabkota_final.csv")
    full = pd.read_parquet(PRODUCED_DIR / "dataset_h3_full.parquet")

    assert len(kab) == 514 and len(kab_csv) == 514
    assert kab["adm2_pcode"].is_unique
    assert kab["adm1_pcode"].nunique() == 34
    assert full["adm1_pcode"].nunique() == 34
    assert int(kab.loc[kab["adm2_pcode"] == "ID6302", "is_kota"].iloc[0]) == 0
    assert not any(c.endswith(("_x", "_y")) for c in kab.columns)
    assert not any(c.endswith(("_x", "_y")) for c in full.columns)


def test_anti_leakage_x_isolation_and_scaling_manifest() -> None:
    assert len(PREDICTOR_X_COLUMNS) == 26
    assert len(CLUSTERING_FEATURES) == 8
    assert {"iforest_score", "lof_score"}.issubset(LEAKAGE_FORBIDDEN_IN_X)
    assert "pop_per_bts" not in PREDICTOR_X_COLUMNS
    assert "pop_per_bts" not in CLUSTERING_FEATURES
    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)

    full = pd.read_parquet(PRODUCED_DIR / "dataset_h3_full.parquet")
    measured = pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet")
    scaled = pd.read_parquet(PRODUCED_DIR / "dataset_h3_scaled.parquet")

    assert len(scaled) == len(full)
    x_cols = [f"x_{c}" for c in PREDICTOR_X_COLUMNS]
    clust_cols = [f"clust_{c}" for c in CLUSTERING_FEATURES]
    assert set(x_cols).issubset(set(scaled.columns))
    assert set(clust_cols).issubset(set(scaled.columns))
    assert set(scaled.columns).isdisjoint({f"x_{c}" for c in LEAKAGE_FORBIDDEN_IN_X})

    assert int(full[PREDICTOR_X_COLUMNS].isna().sum().sum()) == 0
    assert int(measured[PREDICTOR_X_COLUMNS].isna().sum().sum()) == 0
    assert int(scaled[x_cols].isna().sum().sum()) == 0
    assert int(scaled.loc[scaled["is_measured_ookla"] == 1, clust_cols].isna().sum().sum()) == 0

    for name, df in (("full", full), ("measured", measured)):
        zero_bts = df["bts_count"] == 0
        assert zero_bts.any()
        assert (df.loc[zero_bts, "pop_per_bts"] == 0.0).all(), f"Expected pop_per_bts==0.0 when bts_count==0 in {name}"
        for col in ("has_bts", "bts_per_1k_pop", "dist_nearest_bts_km", "pop_density_per_km2"):
            assert col in df.columns, f"Missing {col} in {name}"
            assert int(df[col].isna().sum()) == 0, f"Unexpected NaNs in {name}.{col}"

    scaled_meas = scaled.loc[scaled["is_measured_ookla"] == 1]
    assert set(scaled_meas["clust_has_bts"].unique()).issubset({0.0, 1.0})
    for col in clust_cols:
        if col == "clust_has_bts":
            continue
        col_std = float(scaled_meas[col].std(ddof=0))
        assert 0.8 <= col_std <= 1.2, f"{col} measured std={col_std:.4f} outside [0.8, 1.2]"

    manifest = json.loads((PRODUCED_DIR / "feature_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["feature_groups"]["predictor_x_raw"]) == 26
    assert len(manifest["feature_groups"]["clustering_raw"]) == 8


def test_layer2_non_deletion_and_anomaly_audit_parity() -> None:
    measured = pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet")
    kab = pd.read_parquet(PRODUCED_DIR / "dataset_kabkota_final.parquet")
    audit_csv = pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv")
    audit_geo = gpd.read_file(PRODUCED_DIR / "maps" / "anomali_jaringan_audit.geojson", engine="pyogrio")

    assert (measured["is_anomaly"] == (measured["flag_iforest"] & measured["flag_lof"])).all()
    flagged = measured.loc[measured["is_anomaly"] == 1]
    assert len(flagged) > 0
    assert len(flagged) == len(audit_csv) == len(audit_geo)
    assert set(flagged["h3_index"]) == set(audit_csv["h3_index"]) == set(audit_geo["h3_index"])
    assert int(kab["anomaly_consensus_count"].sum()) == len(audit_csv)
    assert set(audit_csv["anomaly_category"]).issubset(
        {"congested_urban", "isolated_high_speed", "extreme_latency", "other_multivariate"}
    )


def test_required_eda_figures_exist_and_nonempty() -> None:
    for rel_path in (
        "eda_figures/fig00_raw_vs_processed_quality.png",
        "eda_figures/fig02a_outlier_layer1_domain_vs_iqr.png",
        "eda_figures/fig02b_outlier_layer2_iforest_lof_diagnostic.png",
    ):
        fig_path = PRODUCED_DIR / rel_path
        assert fig_path.is_file(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 20 * 1024, f"Figure too small: {fig_path}"


def test_sqlite_integrity_tables_and_indexes() -> None:
    sqlite_info = validate_sqlite_dw(SQLITE_PATH)
    assert sqlite_info["integrity_check"] == "ok"

    step1_tables = {
        "stg_ookla_land",
        "stg_opencellid",
        "stg_kontur_res8",
        "ref_codab_admin2",
        "ref_bps_provinsi_38",
        "ref_bps_provinsi_34",
        "ref_bps_pelanggan_2023",
        "ref_bps_sig_relasi",
    }
    assert step1_tables.issubset(set(sqlite_info["tables"]))
    assert set(REQUIRED_SQLITE_INDEXES.keys()).issubset(set(sqlite_info["tables"]))

    conn = sqlite3.connect(SQLITE_PATH)
    try:
        cnt_full = conn.execute("SELECT COUNT(*) FROM dataset_h3_full").fetchone()[0]
        cnt_meas = conn.execute("SELECT COUNT(*) FROM dataset_h3_measured").fetchone()[0]
        cnt_kab = conn.execute("SELECT COUNT(*) FROM dataset_kabkota_final").fetchone()[0]
        cnt_anom = conn.execute("SELECT COUNT(*) FROM anomali_jaringan_audit").fetchone()[0]
    finally:
        conn.close()

    assert cnt_full == len(pd.read_parquet(PRODUCED_DIR / "dataset_h3_full.parquet"))
    assert cnt_meas == len(pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet"))
    assert cnt_kab == 514
    assert cnt_anom == len(pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv"))
