import json
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLUSTERING_FEATURES, LEAKAGE_FORBIDDEN_IN_X, PREDICTOR_X_COLUMNS, PRODUCED_DIR, SQLITE_PATH

MAPS_DIR = PRODUCED_DIR / "maps"

CSV_PARQUET_PAIRS = [
    ("dataset_h3_full", 47888, 94),
    ("dataset_h3_measured", 21117, 94),
    ("dataset_h3_scaled", 47888, 40),
    ("dataset_kabkota_final", 514, 88),
    ("clustering_h3_results", 21117, 33),
    ("clustering_kabkota_results", 514, 37),
    ("classification_h3_predictions", 21117, 24),
    ("nowcasting_mnar_predictions", 26768, 21),
]

TYPOLOGIES_4 = {
    "High-Speed Metro",
    "Adequate Access (Unmapped-BTS / Semi-Urban)",
    "High-Latency Rural / Transitional",
    "Populated Blankspot / Critical Deficit",
}

EXPECTED_MODELS = {
    "dummy_majority",
    "logreg_balanced",
    "svc_rbf",
    "rf_balanced",
    "lgbm_balanced",
}

WRANGLING_AND_REF_TABLES_12 = {
    "stg_ookla_land",
    "stg_opencellid",
    "stg_kontur_res8",
    "ref_codab_admin2",
    "ref_bps_provinsi_38",
    "ref_bps_provinsi_34",
    "ref_bps_pelanggan_2023",
    "ref_bps_sig_relasi",
    "dataset_h3_full",
    "dataset_h3_measured",
    "dataset_kabkota_final",
    "anomali_jaringan_audit",
}

MODELING_TABLES_4 = {
    "clustering_h3_results": {"h3_index", "adm1_pcode", "adm2_pcode"},
    "clustering_kabkota_results": {"adm1_pcode", "adm2_pcode"},
    "classification_h3_predictions": {"h3_index", "adm1_pcode", "adm2_pcode"},
    "nowcasting_mnar_predictions": {"h3_index", "adm1_pcode", "adm2_pcode"},
}


@pytest.mark.parametrize("stem,expected_rows,expected_cols", CSV_PARQUET_PAIRS)
def test_csv_parquet_shape_parity(stem: str, expected_rows: int, expected_cols: int) -> None:
    pq = pd.read_parquet(PRODUCED_DIR / f"{stem}.parquet")
    cs = pd.read_csv(PRODUCED_DIR / f"{stem}.csv", low_memory=False)
    assert pq.shape == (expected_rows, expected_cols)
    assert cs.shape == (expected_rows, expected_cols)
    assert list(pq.columns) == list(cs.columns)


def test_auxiliary_csv_parquet_tables() -> None:
    measured = pd.read_parquet(PRODUCED_DIR / "dataset_h3_measured.parquet")
    kab = pd.read_parquet(PRODUCED_DIR / "dataset_kabkota_final.parquet")
    anom = pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv")
    anom_geo = gpd.read_file(MAPS_DIR / "anomali_jaringan_audit.geojson", engine="pyogrio")
    shap_imp = pd.read_csv(PRODUCED_DIR / "shap_feature_importance.csv")
    shap_vals = pd.read_parquet(PRODUCED_DIR / "shap_values_measured.parquet")
    whatif = pd.read_csv(PRODUCED_DIR / "whatif_simulation.csv")

    flagged = measured.loc[measured["is_anomaly"] == 1]
    assert len(anom) > 0
    assert len(flagged) == len(anom) == len(anom_geo) == int(kab["anomaly_consensus_count"].sum())
    assert set(flagged["h3_index"]) == set(anom["h3_index"]) == set(anom_geo["h3_index"])
    assert shap_imp.shape == (26, 7)
    assert shap_vals.shape == (21117, 29)
    assert len(whatif) == 42814


@pytest.mark.parametrize(
    "filename,expected_rows,layer",
    [
        ("dataset_h3_full.gpkg", 47888, "h3_full"),
        ("dataset_kabkota_final.gpkg", 514, "kabkota"),
        ("dataset_kabkota_final.geojson", 514, None),
        ("anomali_jaringan_audit.geojson", None, None),
    ],
)
def test_geospatial_vector_exports(filename: str, expected_rows: int | None, layer: str | None) -> None:
    path = MAPS_DIR / filename
    assert path.is_file()
    gdf = gpd.read_file(path, layer=layer, engine="pyogrio") if layer else gpd.read_file(path, engine="pyogrio")
    if expected_rows is not None:
        assert len(gdf) == expected_rows
    else:
        anom_csv = pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv")
        assert len(gdf) > 0
        assert len(gdf) == len(anom_csv)
    assert gdf.crs is not None and gdf.crs.to_epsg() == 4326
    assert gdf.geometry.notna().all()
    assert gdf.geometry.is_valid.all()
    assert set(gdf.geometry.geom_type.unique()).issubset({"Polygon", "MultiPolygon"})


def test_interactive_folium_html_export() -> None:
    html_path = MAPS_DIR / "peta_interaktif_telecom_h3.html"
    assert html_path.is_file()
    size_bytes = html_path.stat().st_size
    assert 0 < size_bytes < 15 * 1024 * 1024
    text = html_path.read_text(encoding="utf-8", errors="ignore")
    lower_text = text.lower()
    assert "leaflet" in lower_text
    assert "tile.openstreetmap.org" not in lower_text, "OpenStreetMap tiles cause 403 when opened via file:///"
    assert "basemaps.cartocdn.com" not in lower_text, "CartoDB free tiles render API KEY REQUIRED watermark"
    assert "arcgisonline.com" in lower_text
    assert "--color-highlighter-mint" in text
    assert "#161b13" in text
    assert "ATLAS TELEKOM ID" in text


def test_independent_atlas_html_and_anomaly_audit_report() -> None:
    import base64
    import gzip
    import re

    atlas_path = MAPS_DIR / "atlas_interaktif_h3_indonesia.html"
    assert atlas_path.is_file()
    size_bytes = atlas_path.stat().st_size
    assert 1 * 1024 * 1024 < size_bytes < 15 * 1024 * 1024

    atlas_text = atlas_path.read_text(encoding="utf-8", errors="ignore")
    atlas_lower = atlas_text.lower()
    assert "tile.openstreetmap.org" not in atlas_lower
    assert "basemaps.cartocdn.com" not in atlas_lower
    assert "arcgisonline.com" in atlas_lower
    assert "#e2ffcc" in atlas_text and "#161b13" in atlas_text and "#dde2e4" in atlas_text
    assert "3,82 km" in atlas_text

    m = re.search(r'<script id="atlas-payload-b64" type="text/plain">([^<]+)</script>', atlas_text)
    assert m is not None, "Missing compressed payload in independent atlas HTML"
    payload = json.loads(gzip.decompress(base64.b64decode(m.group(1))).decode("utf-8"))
    assert payload["n"] == 47888
    assert len(payload["h3"]) == 47888
    assert len(payload["hex"]) == 47888 * 12
    assert len(payload["kabkota"]) == 514
    assert len(payload["anomalies"]) == 139

    audit_md = PRODUCED_DIR / "audit_anomali_lapis2_139_sel.md"
    assert audit_md.is_file()
    audit_text = audit_md.read_text(encoding="utf-8")
    anom_df = pd.read_csv(PRODUCED_DIR / "anomali_jaringan_audit.csv")
    for h3_id in anom_df["h3_index"].astype(str):
        assert h3_id in audit_text, f"Missing anomaly {h3_id} in audit report"


def _assert_honest_typology_profiles(profiles: dict, scope: str) -> None:
    if "Congested Urban" in profiles:
        prof = profiles["Congested Urban"]
        assert prof["pct_urban"] >= 50.0, f"{scope}: Congested Urban pct_urban={prof['pct_urban']} < 50"
        assert (
            prof["underperforming_rate"] >= 20.0
            or prof["median_avg_d_mbps"] < 30.0
            or prof["median_avg_lat_ms"] >= 50.0
        ), f"{scope}: Congested Urban profile is neither congested nor underperforming: {prof}"
    else:
        assert "Congested Urban" not in profiles


def test_clustering_metrics_and_typologies() -> None:
    assert len(CLUSTERING_FEATURES) == 8
    metrics = json.loads((PRODUCED_DIR / "clustering_metrics.json").read_text(encoding="utf-8"))
    h3_m = metrics["h3"]
    kab_m = metrics["kabkota"]

    assert {"kmeans_sweep", "hdbscan", "gmm", "fcm"}.issubset(h3_m.keys())
    assert h3_m["n_rows"] == 21117
    assert len(h3_m["hdbscan"]["grid"]) == 12
    assert kab_m["n_total"] == 514
    assert kab_m["n_measured"] == 508
    assert kab_m["n_unmapped_small_kota"] == 6
    assert len(kab_m["unmapped_small_kota"]) == 6

    _assert_honest_typology_profiles(h3_m["typology_profiles"], "h3")
    _assert_honest_typology_profiles(kab_m["typology_profiles"], "kabkota")
    assert set(h3_m["typology_profiles"].keys()) == TYPOLOGIES_4
    assert set(kab_m["typology_profiles"].keys()) == TYPOLOGIES_4

    for sweep in (h3_m["fcm"]["sweep"], kab_m["fcm"]["sweep"]):
        assert len(sweep) >= 4
        for row in sweep:
            assert 0.0 < row["fpc"] <= 1.0

    h3_res = pd.read_parquet(PRODUCED_DIR / "clustering_h3_results.parquet")
    kab_res = pd.read_parquet(PRODUCED_DIR / "clustering_kabkota_results.parquet")

    assert len(h3_res) == 21117
    assert set(h3_res["operational_typology"].unique()) == TYPOLOGIES_4
    fcm_cols = [f"fcm_u_cluster_{i}" for i in range(4)]
    assert h3_res[fcm_cols].sum(axis=1).between(0.999, 1.001).all()

    assert len(kab_res) == 514
    assert set(kab_res["operational_typology"].unique()) == TYPOLOGIES_4 | {"Unmapped Small Kota (<36 km2)"}
    unmapped = kab_res.loc[kab_res["measured_h3_count"] == 0]
    assert len(unmapped) == 6
    assert (unmapped["operational_typology"] == "Unmapped Small Kota (<36 km2)").all()


def test_classification_cv_antileakage_nowcasting_and_whatif() -> None:
    assert len(PREDICTOR_X_COLUMNS) == 26
    assert {"iforest_score", "lof_score"}.issubset(LEAKAGE_FORBIDDEN_IN_X)
    assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)

    metrics = json.loads((PRODUCED_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset"]["predictor_columns"] == PREDICTOR_X_COLUMNS
    assert set(metrics["primary_cv"]["models"].keys()) == EXPECTED_MODELS
    assert set(metrics["secondary_cv_groupkfold"]["models"].keys()) == EXPECTED_MODELS
    assert {r["model"] for r in metrics["cv_benchmark_comparison"]} == EXPECTED_MODELS

    best_name = metrics["best_model"]["name"]
    best_entry = metrics["primary_cv"]["models"][best_name]
    cal_raw = best_entry["calibration_raw"]
    cal_cal = best_entry["calibration_calibrated"]
    assert cal_cal["ece_10bin"] < cal_raw["ece_10bin"]
    assert cal_cal["ece_10bin"] < 0.05

    for model_name, model_entry in metrics["primary_cv"]["models"].items():
        boot = model_entry["bootstrap_95ci"]
        assert boot["method"] == "province_cluster_bootstrap", f"{model_name} missing province_cluster_bootstrap"
        assert boot["n_clusters"] == 34, f"{model_name} n_clusters={boot['n_clusters']}"

    assert len(metrics["ablation_study"]) == 5
    sparse_val = metrics["nowcasting_mnar"]["sparse_lt5_validation"]
    assert sparse_val["n_matched_mnar_cells"] >= 5000

    oof = pd.read_parquet(PRODUCED_DIR / "classification_h3_predictions.parquet")
    assert len(oof) == 21117
    prob_cols = ["oof_prob"] + [f"oof_prob_{m}" for m in EXPECTED_MODELS]
    assert int(oof[prob_cols].isna().sum().sum()) == 0
    for col in prob_cols:
        assert oof[col].between(0.0, 1.0).all()

    # Every province must belong to a single CV fold so zero provinces cross train/val splits.
    assert oof["cv_fold"].nunique() == 5
    folds_per_prov = oof.groupby("adm1_pcode")["cv_fold"].nunique()
    assert (folds_per_prov == 1).all()

    mnar = pd.read_parquet(PRODUCED_DIR / "nowcasting_mnar_predictions.parquet")
    assert len(mnar) == 26768
    assert mnar["risk_prob_underperforming"].notna().all()
    assert mnar["risk_prob_underperforming"].between(0.0, 1.0).all()

    shap_imp = pd.read_csv(PRODUCED_DIR / "shap_feature_importance.csv")
    assert set(shap_imp["feature"]) == set(PREDICTOR_X_COLUMNS)
    assert (shap_imp["mean_abs_shap"] >= 0.0).all()
    assert float(shap_imp["mean_abs_shap"].sum()) > 0.0

    whatif = pd.read_csv(PRODUCED_DIR / "whatif_simulation.csv")
    high_risk = whatif.loc[
        whatif["cohort"].isin(["mnar_bts0_pop1000", "measured_bts0_pop1000"])
        & (whatif["is_high_risk_baseline"] == 1)
    ]
    assert len(high_risk) > 0
    for subset_name, sub_df in (
        ("combined_pop1000_high_risk", high_risk),
        ("all_high_risk", whatif.loc[whatif["is_high_risk_baseline"] == 1]),
    ):
        base_mean = float(sub_df["prob_baseline"].mean())
        p1 = float(sub_df["prob_plus1"].mean())
        p3 = float(sub_df["prob_plus3"].mean())
        p5 = float(sub_df["prob_plus5"].mean())
        assert p1 < base_mean, f"{subset_name}: prob_plus1={p1} >= baseline={base_mean}"
        assert p5 <= p3 + 0.01, f"{subset_name}: prob_plus5={p5} > prob_plus3+0.01={p3 + 0.01}"
        for k in (1, 3, 5):
            assert float(sub_df[f"prob_plus{k}"].mean()) < base_mean
            assert float(sub_df[f"delta_plus{k}"].mean()) < 0.0


def test_required_figures_exist_and_nonempty() -> None:
    required_figures = (
        "eda_figures/fig02a_outlier_layer1_domain_vs_iqr.png",
        "eda_figures/fig02b_outlier_layer2_iforest_lof_diagnostic.png",
        "modeling_figures/fig_m03b_calibration_ablation_ci.png",
    )
    for rel_path in required_figures:
        fig_path = PRODUCED_DIR / rel_path
        assert fig_path.is_file(), f"Missing figure: {fig_path}"
        assert fig_path.stat().st_size > 20 * 1024, f"Figure too small: {fig_path}"


def test_sqlite_dw_full_tables_and_indexes() -> None:
    conn = sqlite3.connect(SQLITE_PATH)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert WRANGLING_AND_REF_TABLES_12.issubset(tables)
        assert set(MODELING_TABLES_4.keys()).issubset(tables)

        for tbl, req_cols in MODELING_TABLES_4.items():
            indexed_cols = set()
            for idx_row in conn.execute(f"PRAGMA index_list('{tbl}')").fetchall():
                idx_name = idx_row[1]
                for col_row in conn.execute(f"PRAGMA index_info('{idx_name}')").fetchall():
                    indexed_cols.add(col_row[2])
            assert req_cols.issubset(indexed_cols), f"Missing indexed cols on {tbl}: {req_cols - indexed_cols}"

        assert conn.execute("SELECT COUNT(*) FROM clustering_h3_results").fetchone()[0] == 21117
        assert conn.execute("SELECT COUNT(*) FROM clustering_kabkota_results").fetchone()[0] == 514
        assert conn.execute("SELECT COUNT(*) FROM classification_h3_predictions").fetchone()[0] == 21117
        assert conn.execute("SELECT COUNT(*) FROM nowcasting_mnar_predictions").fetchone()[0] == 26768
    finally:
        conn.close()
