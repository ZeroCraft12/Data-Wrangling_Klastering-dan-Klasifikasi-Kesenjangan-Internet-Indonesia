import importlib.util
import json
import sqlite3
import sys
import time
from pathlib import Path

import h3
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bps_parser import parse_and_save_bps
from src.cleaning import (
    apply_layer1_opencellid_cleaning,
    apply_layer1_ookla_cleaning,
    build_missingness_audit,
    clean_codab_admin2,
    verify_entity_resolution,
)
from src.config import (
    LEAKAGE_FORBIDDEN_IN_X,
    PANDERA_REQUIRED_14_COLS,
    PREDICTOR_X_COLUMNS,
    RAW_DIR,
    REFINED_DIR,
    SQLITE_PATH,
)
from src.ingestion import ingest_kontur, ingest_ookla, ingest_opencellid, load_codab_layers


def run_step1_smoke() -> dict:
    """Execute full Step 1 ingestion, BPS parsing, cleaning, SQLite staging, and contract checks."""
    t0 = time.perf_counter()

    assert importlib.util.find_spec("duckdb") is None, "DuckDB is strictly forbidden"
    assert importlib.util.find_spec("polars") is None, "Polars is strictly forbidden"
    for api_name in ("latlng_to_cell", "cell_to_parent", "cell_to_latlng", "cell_area"):
        assert hasattr(h3, api_name), f"Missing H3 v4 API: {api_name}"
    assert (RAW_DIR / "sumber_data_raw.txt").is_file(), "Junction data/01_raw missing or unreadable"
    assert len(PANDERA_REQUIRED_14_COLS) == 14
    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)

    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_PATH)

    try:
        t_step = time.perf_counter()
        admin0, admin1, admin2 = load_codab_layers()
        assert len(admin0) == 1 and len(admin1) == 34 and len(admin2) == 522
        t_codab = time.perf_counter() - t_step

        t_step = time.perf_counter()
        ookla_land, ookla_ingest_audit = ingest_ookla(admin0, conn)
        assert ookla_ingest_audit["raw_rows"] == 1616242
        t_ookla = time.perf_counter() - t_step

        t_step = time.perf_counter()
        ocid_land, ocid_ingest_audit = ingest_opencellid(admin0, conn)
        assert ocid_ingest_audit["raw_rows"] == 64798
        t_ocid = time.perf_counter() - t_step

        t_step = time.perf_counter()
        kontur_df, kontur_audit = ingest_kontur(conn)
        assert kontur_audit["rows"] == 874919
        t_kontur = time.perf_counter() - t_step

        t_step = time.perf_counter()
        bps38, bps34, bps_audit = parse_and_save_bps(conn)
        assert len(bps38) == 38 and len(bps34) == 34
        dki = bps34.loc[bps34["adm1_pcode"] == "ID31"].iloc[0]
        assert dki["bps_desa_4g5g_2025"] == 267.0 and dki["bps_desa_nosignal_2025"] == 0.0
        assert abs(dki["bps_pct_desa_4g5g_2025"] - 100.0) < 1e-6
        assert bps34.loc[bps34["adm1_pcode"] == "ID91", "bps_desa_bts_2021"].iloc[0] == 432.0
        assert bps34.loc[bps34["adm1_pcode"] == "ID94", "bps_desa_bts_2021"].iloc[0] == 609.0
        bps_x_cols = [c for c in PREDICTOR_X_COLUMNS if c.startswith("bps_")]
        assert int(bps34[bps_x_cols].isna().sum().sum()) == 0
        t_bps = time.perf_counter() - t_step

        t_step = time.perf_counter()
        admin2_clean = clean_codab_admin2(admin2, conn)
        er_audit = verify_entity_resolution(admin1, admin2_clean, bps38, bps34)
        assert er_audit["admin2_valid_count"] == 514
        assert er_audit["twin_pair_count"] == 26
        assert er_audit["kotabaru_is_kota"] == 0

        ookla_clean, ookla_clean_audit = apply_layer1_ookla_cleaning(ookla_land)
        ocid_clean, ocid_clean_audit = apply_layer1_opencellid_cleaning(ocid_land)
        missing_audit = build_missingness_audit(
            ookla_land, ookla_clean, ocid_clean, kontur_df, bps38, bps34
        )
        t_clean = time.perf_counter() - t_step

        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        expected_tables = {
            "stg_ookla_land",
            "stg_opencellid",
            "stg_kontur_res8",
            "ref_codab_admin2",
            "ref_bps_provinsi_38",
            "ref_bps_provinsi_34",
            "ref_bps_pelanggan_2023",
            "ref_bps_sig_relasi",
        }
        assert expected_tables.issubset(set(tables))
    finally:
        conn.close()

    total_sec = time.perf_counter() - t0
    summary = {
        "timings_sec": {
            "codab_load": round(t_codab, 2),
            "ookla_ingest": round(t_ookla, 2),
            "opencellid_ingest": round(t_ocid, 2),
            "kontur_ingest": round(t_kontur, 2),
            "bps_parse": round(t_bps, 2),
            "cleaning_and_audit": round(t_clean, 2),
            "total": round(total_sec, 2),
        },
        "ookla_ingest": ookla_ingest_audit,
        "ookla_clean": ookla_clean_audit,
        "opencellid_ingest": ocid_ingest_audit,
        "opencellid_clean": ocid_clean_audit,
        "kontur": kontur_audit,
        "bps": bps_audit,
        "entity_resolution": er_audit,
        "missingness": missing_audit,
        "sqlite_tables": tables,
        "sqlite_size_mb": round(SQLITE_PATH.stat().st_size / (1024 * 1024), 2),
        "refined_columns": {
            "ookla_clean_refined": list(pd.read_parquet(REFINED_DIR / "ookla_clean_refined.parquet").columns),
            "opencellid_clean_refined": list(pd.read_parquet(REFINED_DIR / "opencellid_clean_refined.parquet").columns),
            "codab_admin2_514": [c for c in admin2_clean.columns if c != "geometry"] + ["geometry"],
            "bps_provinsi_34_codab": list(bps34.columns),
        },
    }
    return summary


def test_step1_pipeline() -> None:
    summary = run_step1_smoke()
    assert summary["ookla_clean"]["output_clean_rows"] > 0
    assert summary["opencellid_clean"]["output_clean_rows"] > 0
    assert (REFINED_DIR / "audit_missingness.json").is_file()


if __name__ == "__main__":
    result = run_step1_smoke()
    print(json.dumps(result, indent=2, default=str))
