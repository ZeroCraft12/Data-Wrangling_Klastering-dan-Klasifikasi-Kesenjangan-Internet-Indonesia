import importlib.util
import json
import sqlite3
import time

from src.bps_parser import parse_and_save_bps
from src.cleaning import (
    apply_layer1_opencellid_cleaning,
    apply_layer1_ookla_cleaning,
    build_missingness_audit,
    clean_codab_admin2,
    verify_entity_resolution,
)
from src.config import PRODUCED_DIR, RAW_DIR, SQLITE_PATH
from src.ingestion import ingest_kontur, ingest_ookla, ingest_opencellid, load_codab_layers
from src.mapping import export_all_produced_csvs, export_geospatial_layers
from src.outlier_scaling import run_layer2_and_scaling
from src.spatial_h3 import build_h3_datasets
from src.validation import validate_all


def _write_produced_sqlite_tables(
    conn: sqlite3.Connection,
    h3_full,
    h3_measured,
    kabkota,
    anomaly_audit_df,
) -> None:
    h3_full.to_sql("dataset_h3_full", conn, if_exists="replace", index=False, chunksize=10000)
    h3_measured.to_sql("dataset_h3_measured", conn, if_exists="replace", index=False, chunksize=10000)
    kabkota.to_sql("dataset_kabkota_final", conn, if_exists="replace", index=False)
    anomaly_audit_df.to_sql("anomali_jaringan_audit", conn, if_exists="replace", index=False)

    index_stmts = [
        "CREATE INDEX IF NOT EXISTS idx_h3_full_index ON dataset_h3_full (h3_index)",
        "CREATE INDEX IF NOT EXISTS idx_h3_full_adm1 ON dataset_h3_full (adm1_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_h3_full_adm2 ON dataset_h3_full (adm2_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_h3_meas_index ON dataset_h3_measured (h3_index)",
        "CREATE INDEX IF NOT EXISTS idx_h3_meas_adm1 ON dataset_h3_measured (adm1_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_h3_meas_adm2 ON dataset_h3_measured (adm2_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_kab_adm2 ON dataset_kabkota_final (adm2_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_kab_adm1 ON dataset_kabkota_final (adm1_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_anom_h3 ON anomali_jaringan_audit (h3_index)",
        "CREATE INDEX IF NOT EXISTS idx_anom_adm1 ON anomali_jaringan_audit (adm1_pcode)",
        "CREATE INDEX IF NOT EXISTS idx_anom_adm2 ON anomali_jaringan_audit (adm2_pcode)",
    ]
    for stmt in index_stmts:
        conn.execute(stmt)
    conn.commit()


def run_pipeline() -> dict:
    """Execute Stages 1-6 end-to-end: ingest, clean, H3 spatial join, Layer 2 outliers, scale, validate."""
    t_start = time.perf_counter()

    assert importlib.util.find_spec("duckdb") is None, "DuckDB is strictly forbidden"
    assert importlib.util.find_spec("polars") is None, "Polars is strictly forbidden"
    assert (RAW_DIR / "sumber_data_raw.txt").is_file(), "Read-only data/01_raw junction unreadable"

    PRODUCED_DIR.mkdir(parents=True, exist_ok=True)
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(SQLITE_PATH)
    try:
        t0 = time.perf_counter()
        admin0, admin1, admin2 = load_codab_layers()
        ookla_land, ookla_ingest_audit = ingest_ookla(admin0, conn)
        ocid_land, ocid_ingest_audit = ingest_opencellid(admin0, conn)
        kontur_df, kontur_audit = ingest_kontur(conn)
        bps38, bps34, bps_audit = parse_and_save_bps(conn)
        admin2_clean = clean_codab_admin2(admin2, conn)
        er_audit = verify_entity_resolution(admin1, admin2_clean, bps38, bps34)
        ookla_clean, ookla_clean_audit = apply_layer1_ookla_cleaning(ookla_land)
        ocid_clean, ocid_clean_audit = apply_layer1_opencellid_cleaning(ocid_land)
        missing_audit = build_missingness_audit(
            ookla_land, ookla_clean, ocid_clean, kontur_df, bps38, bps34
        )
        t_stage1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        h3_full, h3_measured, kabkota, h3_audit = build_h3_datasets(
            ookla_clean, ocid_clean, kontur_df, admin2_clean, bps34
        )
        t_stage_h3 = time.perf_counter() - t0

        t0 = time.perf_counter()
        h3_full, h3_measured, h3_scaled, kabkota, anomaly_audit_df, layer2_audit = run_layer2_and_scaling(
            h3_full, h3_measured, kabkota, PRODUCED_DIR
        )
        t_stage_l2 = time.perf_counter() - t0

        t0 = time.perf_counter()
        h3_full.to_parquet(PRODUCED_DIR / "dataset_h3_full.parquet", engine="pyarrow", index=False)
        h3_measured.to_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet", engine="pyarrow", index=False)
        h3_scaled.to_parquet(PRODUCED_DIR / "dataset_h3_scaled.parquet", engine="pyarrow", index=False)
        kabkota.to_parquet(PRODUCED_DIR / "dataset_kabkota_final.parquet", engine="pyarrow", index=False)
        kabkota.to_csv(PRODUCED_DIR / "dataset_kabkota_final.csv", index=False)
        csv_exports = export_all_produced_csvs(PRODUCED_DIR)
        geospatial_maps = export_geospatial_layers(
            h3_full, kabkota, anomaly_audit_df, admin2_clean, PRODUCED_DIR / "maps"
        )
        _write_produced_sqlite_tables(conn, h3_full, h3_measured, kabkota, anomaly_audit_df)
        t_stage_io = time.perf_counter() - t0
    finally:
        conn.close()

    t0 = time.perf_counter()
    validation_audit = validate_all(
        h3_full, h3_measured, h3_scaled, kabkota, anomaly_audit_df, SQLITE_PATH
    )
    t_stage_val = time.perf_counter() - t0
    total_sec = time.perf_counter() - t_start

    report = {
        "timings_sec": {
            "stage1_ingest_clean_bps": round(t_stage1, 2),
            "stage2_4_spatial_h3": round(t_stage_h3, 2),
            "stage5_6_layer2_scaling": round(t_stage_l2, 2),
            "persist_parquet_csv_sqlite": round(t_stage_io, 2),
            "validation": round(t_stage_val, 2),
            "total": round(total_sec, 2),
        },
        "stage1_ingestion": {
            "ookla_ingest": ookla_ingest_audit,
            "ookla_clean": ookla_clean_audit,
            "opencellid_ingest": ocid_ingest_audit,
            "opencellid_clean": ocid_clean_audit,
            "kontur": kontur_audit,
            "bps": bps_audit,
            "entity_resolution": er_audit,
            "missingness": missing_audit,
        },
        "stage2_4_spatial_h3": h3_audit,
        "stage5_6_layer2_outlier_scaling": layer2_audit,
        "validation": validation_audit,
        "outputs": {
            "dataset_h3_full_columns": list(h3_full.columns),
            "dataset_h3_measured_columns": list(h3_measured.columns),
            "dataset_h3_scaled_columns": list(h3_scaled.columns),
            "dataset_kabkota_final_columns": list(kabkota.columns),
            "sqlite_size_mb": round(SQLITE_PATH.stat().st_size / (1024 * 1024), 2),
        },
        "csv_exports": csv_exports,
        "geospatial_maps": geospatial_maps,
    }
    (PRODUCED_DIR / "pipeline_audit_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps(summary, indent=2, default=str))
