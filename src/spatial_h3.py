import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely import clip_by_rect
from sklearn.neighbors import BallTree

EARTH_RADIUS_KM = 6371.0088

from src.config import (
    H3_RES,
    KONTUR_CSV_PATH,
    OOKLA_MIN_TOTAL_TESTS,
    PREDICTOR_X_COLUMNS,
    REFINED_DIR,
    UNDERPERFORMING_DOWNLOAD_MBPS,
    UNDERPERFORMING_LATENCY_MS,
)


def _subdivide_admin2(admin2_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Split multi-island Kab/Kota polygons into 1-deg boxes so R-tree sjoin and nearest run in ~4s.
    cols = ["adm2_pcode", "adm1_pcode", "adm2_name", "adm1_name", "is_kota", "is_jawa", "pulau"]
    exploded = admin2_gdf[cols + ["geometry"]].sort_values("adm2_pcode").explode(index_parts=False).reset_index(drop=True)
    pieces = []
    for row in exploded.itertuples(index=False):
        geom = row.geometry
        attrs = row[:-1]
        gx0, gy0, gx1, gy1 = geom.bounds
        if (gx1 - gx0) <= 1.0 and (gy1 - gy0) <= 1.0:
            pieces.append((*attrs, geom))
            continue
        for x in np.arange(np.floor(gx0), np.ceil(gx1), 1.0):
            for y in np.arange(np.floor(gy0), np.ceil(gy1), 1.0):
                clipped = clip_by_rect(geom, float(x), float(y), float(x + 1.0), float(y + 1.0))
                if not clipped.is_empty:
                    pieces.append((*attrs, clipped))
    return (
        gpd.GeoDataFrame(pieces, columns=cols + ["geometry"], crs="EPSG:4326")
        .explode(index_parts=False)
        .reset_index(drop=True)
    )


def aggregate_ookla_to_h3(ookla_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate clean Ookla tiles to H3 res-6 using tests-weighted means and A3 sample gating."""
    df = ookla_df[["quadkey", "tile_x", "tile_y", "avg_d_mbps", "avg_u_mbps", "avg_lat_ms", "tests", "devices", "quarter"]].copy()
    uniq_tiles = df[["quadkey", "tile_x", "tile_y"]].drop_duplicates("quadkey")
    qk_to_h3 = dict(
        zip(
            uniq_tiles["quadkey"],
            (h3.latlng_to_cell(y, x, H3_RES) for y, x in zip(uniq_tiles["tile_y"], uniq_tiles["tile_x"])),
        )
    )
    df["h3_index"] = df["quadkey"].map(qk_to_h3)
    df["d_weighted"] = df["avg_d_mbps"] * df["tests"]
    df["u_weighted"] = df["avg_u_mbps"] * df["tests"]
    df["l_weighted"] = df["avg_lat_ms"] * df["tests"]

    agg = df.groupby("h3_index", as_index=False).agg(
        d_weighted=("d_weighted", "sum"),
        u_weighted=("u_weighted", "sum"),
        l_weighted=("l_weighted", "sum"),
        total_tests=("tests", "sum"),
        total_devices=("devices", "sum"),
        quarters_observed=("quarter", "nunique"),
    )
    agg["avg_d_mbps"] = agg["d_weighted"] / agg["total_tests"]
    agg["avg_u_mbps"] = agg["u_weighted"] / agg["total_tests"]
    agg["avg_lat_ms"] = agg["l_weighted"] / agg["total_tests"]
    agg["upload_download_ratio"] = agg["avg_u_mbps"] / agg["avg_d_mbps"]
    agg = agg.drop(columns=["d_weighted", "u_weighted", "l_weighted"])

    agg["is_measured_ookla"] = (agg["total_tests"] >= OOKLA_MIN_TOTAL_TESTS).astype(int)
    lt5_mask = agg["is_measured_ookla"] == 0
    lt5_count = int(lt5_mask.sum())

    # Mask sub-threshold H3 cells as NaN so small-sample tiles never pollute ground truth.
    ookla_value_cols = [
        "avg_d_mbps",
        "avg_u_mbps",
        "avg_lat_ms",
        "upload_download_ratio",
        "total_tests",
        "total_devices",
        "quarters_observed",
    ]
    agg.loc[lt5_mask, ookla_value_cols] = np.nan

    audit = {
        "total_ookla_h3_cells": int(len(agg)),
        "measured_ookla_h3_cells": int((agg["is_measured_ookla"] == 1).sum()),
        "lt5_tests_masked_h3_cells": lt5_count,
        "lt5_tests_masked_pct": round((lt5_count / len(agg)) * 100.0, 4) if len(agg) else 0.0,
    }
    return agg, audit


def aggregate_opencellid_to_h3(bts_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate clean OpenCelliD towers to H3 res-6 infrastructure features."""
    df = bts_df[["lat", "lon", "radio", "net", "range"]].copy()
    df["h3_index"] = [h3.latlng_to_cell(y, x, H3_RES) for y, x in zip(df["lat"], df["lon"])]
    df["is_lte"] = (df["radio"] == "LTE").astype(int)
    df["is_nr"] = (df["radio"] == "NR").astype(int)
    df["is_2g3g"] = df["radio"].isin(["GSM", "UMTS"]).astype(int)

    agg = df.groupby("h3_index", as_index=False).agg(
        bts_count=("radio", "count"),
        lte_count=("is_lte", "sum"),
        nr_5g_count=("is_nr", "sum"),
        legacy_2g3g_count=("is_2g3g", "sum"),
        operator_diversity=("net", "nunique"),
        avg_bts_range_m=("range", "mean"),
        median_bts_range_m=("range", "median"),
    )
    agg["lte_plus_ratio"] = (agg["lte_count"] + agg["nr_5g_count"]) / agg["bts_count"]
    agg["has_bts"] = 1

    audit = {
        "bts_h3_cells": int(len(agg)),
        "total_bts_rows": int(agg["bts_count"].sum()),
    }
    return agg, audit


def aggregate_kontur_to_h3(kontur_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Roll up Kontur res-8 population cells to H3 res-6 via deterministic parent mapping."""
    df = pd.read_csv(KONTUR_CSV_PATH) if kontur_df is None else kontur_df
    work = pd.DataFrame(
        {
            "h3_index": [h3.cell_to_parent(c, H3_RES) for c in df["h3"]],
            "population": df["population"].to_numpy(),
            "h3_res8": df["h3"].to_numpy(),
        }
    )
    agg = work.groupby("h3_index", as_index=False).agg(
        population_total=("population", "sum"),
        kontur_res8_cells=("h3_res8", "count"),
    )
    audit = {
        "kontur_res8_rows": int(len(df)),
        "kontur_res6_cells": int(len(agg)),
        "population_sum": float(agg["population_total"].sum()),
    }
    return agg, audit


def _assign_admin_boundaries(
    h3_df: pd.DataFrame,
    admin2_gdf: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, dict]:
    sub_admin2 = _subdivide_admin2(admin2_gdf)
    adm_cols = ["adm2_pcode", "adm1_pcode", "adm2_name", "adm1_name", "is_kota", "is_jawa", "pulau"]

    pts = gpd.GeoDataFrame(
        h3_df[["h3_index"]],
        geometry=gpd.points_from_xy(h3_df["center_lon"], h3_df["center_lat"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, sub_admin2[adm_cols + ["geometry"]], how="left", predicate="intersects")
    joined = joined.drop_duplicates("h3_index", keep="first")

    matched = joined.dropna(subset=["adm2_pcode"]).drop(columns=["geometry", "index_right"])
    unmatched = joined.loc[joined["adm2_pcode"].isna(), ["h3_index", "geometry"]]

    max_dist_m = 0.0
    nearest_count = int(len(unmatched))
    if nearest_count > 0:
        # Project to EPSG:3857 so coastal/archipelago fallback distances are measured in meters.
        nearest = gpd.sjoin_nearest(
            unmatched.to_crs("EPSG:3857"),
            sub_admin2[adm_cols + ["geometry"]].to_crs("EPSG:3857"),
            how="left",
            distance_col="dist_m",
        ).drop_duplicates("h3_index", keep="first")
        max_dist_m = float(nearest["dist_m"].max())
        nearest_clean = nearest.drop(columns=["geometry", "index_right", "dist_m"])
        combined = pd.concat([matched, nearest_clean], ignore_index=True)
    else:
        combined = matched.copy()

    out = h3_df.merge(combined, on="h3_index", how="left", validate="one_to_one")
    assert int(out["adm1_pcode"].isna().sum()) == 0, "Null adm1_pcode after admin2 spatial join"
    assert int(out["adm2_pcode"].isna().sum()) == 0, "Null adm2_pcode after admin2 spatial join"

    for col in ("is_kota", "is_jawa"):
        out[col] = out[col].astype(int)

    audit = {
        "intersects_matched_count": int(len(matched)),
        "coastal_nearest_assigned_count": nearest_count,
        "coastal_nearest_max_dist_m": round(max_dist_m, 2),
    }
    return out, audit


def build_h3_datasets(
    ookla_clean_df: pd.DataFrame | None = None,
    ocid_clean_df: pd.DataFrame | None = None,
    kontur_df: pd.DataFrame | None = None,
    admin2_gdf: gpd.GeoDataFrame | None = None,
    bps34_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Integrate Ookla, OpenCelliD, Kontur, COD-AB, and BPS into H3 and Kab/Kota datasets."""
    ookla_src = pd.read_parquet(REFINED_DIR / "ookla_clean_refined.parquet") if ookla_clean_df is None else ookla_clean_df
    ocid_src = pd.read_parquet(REFINED_DIR / "opencellid_clean_refined.parquet") if ocid_clean_df is None else ocid_clean_df
    admin2_src = gpd.read_parquet(REFINED_DIR / "codab_admin2_514.parquet") if admin2_gdf is None else admin2_gdf
    bps34_src = pd.read_parquet(REFINED_DIR / "bps_provinsi_34_codab.parquet") if bps34_df is None else bps34_df

    ookla_h3, ookla_audit = aggregate_ookla_to_h3(ookla_src)
    bts_h3, bts_audit = aggregate_opencellid_to_h3(ocid_src)
    kontur_h3, kontur_audit = aggregate_kontur_to_h3(kontur_df)

    ookla_measured_h3 = ookla_h3.loc[ookla_h3["is_measured_ookla"] == 1].copy()
    union_cells = sorted(set(kontur_h3["h3_index"]) | set(ookla_measured_h3["h3_index"]) | set(bts_h3["h3_index"]))

    full = pd.DataFrame({"h3_index": union_cells})
    full = full.merge(kontur_h3, on="h3_index", how="left", validate="one_to_one")
    full = full.merge(ookla_measured_h3, on="h3_index", how="left", validate="one_to_one")
    full = full.merge(bts_h3, on="h3_index", how="left", validate="one_to_one")

    int_zero_cols = [
        "kontur_res8_cells",
        "is_measured_ookla",
        "bts_count",
        "lte_count",
        "nr_5g_count",
        "legacy_2g3g_count",
        "operator_diversity",
        "has_bts",
    ]
    for col in int_zero_cols:
        full[col] = full[col].fillna(0).astype(int)
    for col in ("population_total", "lte_plus_ratio", "avg_bts_range_m", "median_bts_range_m"):
        full[col] = full[col].fillna(0.0).astype(float)

    coords = [h3.cell_to_latlng(c) for c in full["h3_index"]]
    full["center_lat"] = [c[0] for c in coords]
    full["center_lon"] = [c[1] for c in coords]
    full["h3_area_km2"] = [h3.cell_area(c, unit="km^2") for c in full["h3_index"]]

    full["bts_density_per_km2"] = full["bts_count"] / full["h3_area_km2"]
    full["pop_density_per_km2"] = full["population_total"] / full["h3_area_km2"]
    full["bts_per_1k_pop"] = np.where(
        full["bts_count"] > 0,
        (full["bts_count"] * 1000.0) / np.maximum(full["population_total"], 1.0),
        0.0,
    )
    bts_tree = BallTree(np.radians(ocid_src[["lat", "lon"]].to_numpy()), metric="haversine")
    dist_rad, _ = bts_tree.query(np.radians(full[["center_lat", "center_lon"]].to_numpy()), k=1)
    full["dist_nearest_bts_km"] = dist_rad[:, 0] * EARTH_RADIUS_KM
    assert np.isfinite(full["dist_nearest_bts_km"]).all(), "Non-finite dist_nearest_bts_km in full"
    assert (full["dist_nearest_bts_km"] >= 0.0).all(), "Negative dist_nearest_bts_km in full"
    # Unobserved OpenCelliD denominator gets 0.0 when bts_count==0 (instead of cloning population_total);
    # excluded from PREDICTOR_X_COLUMNS and CLUSTERING_FEATURES to prevent zero-denominator distortion.
    full["pop_per_bts"] = np.where(
        full["bts_count"] > 0,
        full["population_total"] / np.maximum(full["bts_count"], 1),
        0.0,
    )
    full["speed_per_bts"] = np.where(
        full["is_measured_ookla"] == 1,
        full["avg_d_mbps"] / np.maximum(full["bts_count"], 1),
        np.nan,
    )
    full["is_populated_mnar"] = ((full["population_total"] > 0) & (full["is_measured_ookla"] == 0)).astype(int)

    full, sjoin_audit = _assign_admin_boundaries(full, admin2_src)
    full["is_urban"] = ((full["is_kota"] == 1) | (full["pop_density_per_km2"] >= 300.0)).astype(int)

    # Drop pulau/is_jawa from BPS right table because COD-AB already carries identical columns.
    bps_join = bps34_src.drop(columns=[c for c in ("pulau", "is_jawa") if c in bps34_src.columns])
    full = full.merge(bps_join, on="adm1_pcode", how="left", validate="many_to_one")

    measured_mask = full["is_measured_ookla"] == 1
    full["target_underperforming"] = np.nan
    full.loc[measured_mask, "target_underperforming"] = (
        (full.loc[measured_mask, "avg_d_mbps"] < UNDERPERFORMING_DOWNLOAD_MBPS)
        | (full.loc[measured_mask, "avg_lat_ms"] > UNDERPERFORMING_LATENCY_MS)
    ).astype(float)

    measured = full.loc[measured_mask].copy().reset_index(drop=True)
    for col in ("target_underperforming", "total_tests", "total_devices", "quarters_observed"):
        measured[col] = measured[col].astype(int)

    for col in PREDICTOR_X_COLUMNS:
        assert col in full.columns, f"Missing predictor column: {col}"
        assert int(full[col].isna().sum()) == 0, f"Unexpected NaNs in full[{col}]"
        assert int(measured[col].isna().sum()) == 0, f"Unexpected NaNs in measured[{col}]"

    kabkota = _build_kabkota_base(full, admin2_src, bps_join, bts_tree=bts_tree)

    target_pos = int(measured["target_underperforming"].sum())
    audit = {
        "ookla_h3": ookla_audit,
        "opencellid_h3": bts_audit,
        "kontur_h3": kontur_audit,
        "spatial_join": sjoin_audit,
        "h3_full_rows": int(len(full)),
        "h3_measured_rows": int(len(measured)),
        "h3_populated_mnar_rows": int(full["is_populated_mnar"].sum()),
        "h3_uninhabited_bts_only_rows": int(((full["population_total"] == 0) & (full["is_measured_ookla"] == 0)).sum()),
        "target_underperforming_count": target_pos,
        "target_adequate_count": int(len(measured) - target_pos),
        "target_underperforming_pct": round((target_pos / len(measured)) * 100.0, 4),
        "kabkota_rows": int(len(kabkota)),
        "kabkota_with_0_h3_centroids": sorted(set(admin2_src["adm2_pcode"]) - set(full["adm2_pcode"])),
    }
    return full, measured, kabkota, audit


def _build_kabkota_base(
    h3_full: pd.DataFrame,
    admin2_gdf: gpd.GeoDataFrame,
    bps_join_df: pd.DataFrame,
    ocid_clean_df: pd.DataFrame | None = None,
    bts_tree: BallTree | None = None,
) -> pd.DataFrame:
    # ponytail: aggregate Kab/Kota metrics from h3_full centroids; 6 small Kota (<36 km2) get 0 H3 cells.
    work = h3_full.copy()
    meas_mask = work["is_measured_ookla"] == 1
    w_tests = work["total_tests"].fillna(0.0)
    work["_d_w"] = np.where(meas_mask, work["avg_d_mbps"] * w_tests, 0.0)
    work["_u_w"] = np.where(meas_mask, work["avg_u_mbps"] * w_tests, 0.0)
    work["_l_w"] = np.where(meas_mask, work["avg_lat_ms"] * w_tests, 0.0)
    work["_range_w"] = work["avg_bts_range_m"] * work["bts_count"]
    work["_target_pos"] = work["target_underperforming"].fillna(0.0)

    agg = work.groupby("adm2_pcode", as_index=False).agg(
        h3_cell_count=("h3_index", "count"),
        measured_h3_count=("is_measured_ookla", "sum"),
        populated_mnar_h3_count=("is_populated_mnar", "sum"),
        population_total=("population_total", "sum"),
        kontur_res8_cells=("kontur_res8_cells", "sum"),
        bts_count=("bts_count", "sum"),
        lte_count=("lte_count", "sum"),
        nr_5g_count=("nr_5g_count", "sum"),
        legacy_2g3g_count=("legacy_2g3g_count", "sum"),
        operator_diversity=("operator_diversity", "max"),
        total_tests=("total_tests", "sum"),
        total_devices=("total_devices", "sum"),
        _d_w=("_d_w", "sum"),
        _u_w=("_u_w", "sum"),
        _l_w=("_l_w", "sum"),
        _range_w=("_range_w", "sum"),
        underperforming_h3_count=("_target_pos", "sum"),
    )

    base_cols = ["adm2_pcode", "adm2_name", "adm1_pcode", "adm1_name", "is_kota", "is_jawa", "pulau", "area_sqkm", "center_lat", "center_lon"]
    base = pd.DataFrame(admin2_gdf[base_cols]).sort_values("adm2_pcode").reset_index(drop=True)
    kab = base.merge(agg, on="adm2_pcode", how="left", validate="one_to_one")

    zero_int_cols = [
        "h3_cell_count",
        "measured_h3_count",
        "populated_mnar_h3_count",
        "kontur_res8_cells",
        "bts_count",
        "lte_count",
        "nr_5g_count",
        "legacy_2g3g_count",
        "operator_diversity",
        "total_tests",
        "total_devices",
        "underperforming_h3_count",
    ]
    for col in zero_int_cols:
        kab[col] = kab[col].fillna(0).astype(int)
    kab["population_total"] = kab["population_total"].fillna(0.0).astype(float)

    has_meas = kab["total_tests"] > 0
    kab["avg_d_mbps"] = np.where(has_meas, kab["_d_w"] / np.maximum(kab["total_tests"], 1), np.nan)
    kab["avg_u_mbps"] = np.where(has_meas, kab["_u_w"] / np.maximum(kab["total_tests"], 1), np.nan)
    kab["avg_lat_ms"] = np.where(has_meas, kab["_l_w"] / np.maximum(kab["total_tests"], 1), np.nan)
    kab["upload_download_ratio"] = np.where(has_meas, kab["avg_u_mbps"] / kab["avg_d_mbps"], np.nan)
    kab["underperforming_rate"] = np.where(
        kab["measured_h3_count"] > 0,
        kab["underperforming_h3_count"] / np.maximum(kab["measured_h3_count"], 1),
        np.nan,
    )
    kab["mnar_cell_ratio"] = np.where(
        kab["h3_cell_count"] > 0,
        kab["populated_mnar_h3_count"] / np.maximum(kab["h3_cell_count"], 1),
        np.nan,
    )

    kab["has_bts"] = (kab["bts_count"] > 0).astype(int)
    kab["bts_density_per_km2"] = kab["bts_count"] / kab["area_sqkm"]
    kab["pop_density_per_km2"] = kab["population_total"] / kab["area_sqkm"]
    kab["bts_per_1k_pop"] = np.where(
        kab["bts_count"] > 0,
        (kab["bts_count"] * 1000.0) / np.maximum(kab["population_total"], 1.0),
        0.0,
    )
    if bts_tree is None:
        if ocid_clean_df is None:
            raise ValueError("Either bts_tree or ocid_clean_df must be provided for dist_nearest_bts_km")
        bts_tree = BallTree(np.radians(ocid_clean_df[["lat", "lon"]].to_numpy()), metric="haversine")
    kab_dist_rad, _ = bts_tree.query(np.radians(kab[["center_lat", "center_lon"]].to_numpy()), k=1)
    kab["dist_nearest_bts_km"] = kab_dist_rad[:, 0] * EARTH_RADIUS_KM
    assert np.isfinite(kab["dist_nearest_bts_km"]).all() and (kab["dist_nearest_bts_km"] >= 0.0).all()
    # Unobserved OpenCelliD denominator gets 0.0 when bts_count==0; excluded from X/clustering.
    kab["pop_per_bts"] = np.where(
        kab["bts_count"] > 0,
        kab["population_total"] / np.maximum(kab["bts_count"], 1),
        0.0,
    )
    kab["lte_plus_ratio"] = np.where(
        kab["bts_count"] > 0,
        (kab["lte_count"] + kab["nr_5g_count"]) / np.maximum(kab["bts_count"], 1),
        0.0,
    )
    kab["avg_bts_range_m"] = np.where(
        kab["bts_count"] > 0,
        kab["_range_w"] / np.maximum(kab["bts_count"], 1),
        0.0,
    )
    kab["is_urban"] = ((kab["is_kota"] == 1) | (kab["pop_density_per_km2"] >= 300.0)).astype(int)
    kab = kab.drop(columns=["_d_w", "_u_w", "_l_w", "_range_w"])

    kab = kab.merge(bps_join_df, on="adm1_pcode", how="left", validate="many_to_one")
    assert len(kab) == 514, f"Expected 514 Kab/Kota rows, got {len(kab)}"
    return kab
