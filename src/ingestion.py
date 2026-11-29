import logging
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from shapely import clip_by_rect

from src.config import (
    CODAB_ZIP_PATH,
    KONTUR_CSV_PATH,
    KONTUR_GPKG_PATH,
    OOKLA_QUARTERS,
    OOKLA_RAW_DIR,
    OPENCELLID_COLUMNS,
    OPENCELLID_RAW_PATH,
    REFINED_DIR,
)

logger = logging.getLogger(__name__)


def _read_codab_layer(layer_name: str, zip_path: Path = CODAB_ZIP_PATH) -> gpd.GeoDataFrame:
    uri = f"zip://{zip_path.resolve().as_posix()}!{layer_name}.shp"
    gdf = gpd.read_file(uri, engine="pyogrio")
    if gdf.crs is None:
        return gdf.set_crs("EPSG:4326")
    if gdf.crs.to_epsg() != 4326:
        return gdf.to_crs("EPSG:4326")
    return gdf


def load_codab_layers() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load national, provincial, and regency COD-AB polygons normalized to EPSG:4326."""
    admin0 = _read_codab_layer("idn_admin0")
    admin1 = _read_codab_layer("idn_admin1")
    admin2 = _read_codab_layer("idn_admin2")
    return admin0, admin1, admin2


def _subdivide_admin0(admin0_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Split 2.5M-vertex island MultiPolygons into 1-deg boxes so R-tree sjoin finishes in seconds.
    exploded = admin0_gdf[["geometry"]].explode(index_parts=False).reset_index(drop=True)
    pieces = []
    for geom in exploded.geometry:
        gx0, gy0, gx1, gy1 = geom.bounds
        if (gx1 - gx0) <= 1.0 and (gy1 - gy0) <= 1.0:
            pieces.append(geom)
        else:
            for x in np.arange(np.floor(gx0), np.ceil(gx1), 1.0):
                for y in np.arange(np.floor(gy0), np.ceil(gy1), 1.0):
                    clipped = clip_by_rect(geom, float(x), float(y), float(x + 1.0), float(y + 1.0))
                    if not clipped.is_empty:
                        pieces.append(clipped)
    return gpd.GeoDataFrame(geometry=pieces, crs="EPSG:4326").explode(index_parts=False).reset_index(drop=True)


def _clip_points_to_admin0(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    sub_admin0_gdf: gpd.GeoDataFrame,
) -> pd.DataFrame:
    pts = gpd.GeoDataFrame(
        {"_orig_idx": df.index},
        geometry=gpd.points_from_xy(df[x_col], df[y_col]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, sub_admin0_gdf[["geometry"]], how="inner", predicate="intersects")
    return df.loc[joined["_orig_idx"].unique()].reset_index(drop=True)


def ingest_ookla(
    admin0_gdf: gpd.GeoDataFrame,
    conn: sqlite3.Connection,
) -> tuple[pd.DataFrame, dict]:
    """Read 7 Ookla Parquet quarters sequentially, unify schema drift, clip to land, and stage to SQLite."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    sub_admin0 = _subdivide_admin0(admin0_gdf)

    coord_chunks = [
        pd.read_parquet(
            OOKLA_RAW_DIR / f"ookla_mobile_indonesia_{q}_raw.parquet",
            engine="pyarrow",
            columns=["quadkey", "tile_x", "tile_y"],
        )
        for q, _ in OOKLA_QUARTERS
    ]
    uniq_tiles = pd.concat(coord_chunks, ignore_index=True)
    uniq_tiles["quadkey"] = uniq_tiles["quadkey"].astype(str)
    uniq_tiles = uniq_tiles.drop_duplicates("quadkey").reset_index(drop=True)
    land_quadkeys = set(_clip_points_to_admin0(uniq_tiles, "tile_x", "tile_y", sub_admin0)["quadkey"])

    chunks: list[pd.DataFrame] = []
    quarter_stats: list[dict] = []
    raw_total = 0

    for idx, (quarter, quarter_date) in enumerate(OOKLA_QUARTERS):
        path = OOKLA_RAW_DIR / f"ookla_mobile_indonesia_{quarter}_raw.parquet"
        df = pd.read_parquet(path, engine="pyarrow")
        raw_rows = len(df)
        raw_total += raw_rows

        # Unify 2026_Q2+ upstream Arrow large_string and double drift against earlier int32 quarters.
        df["quadkey"] = df["quadkey"].astype(str)
        df["tile"] = df["tile"].astype(str)
        df["tile_x"] = df["tile_x"].astype("float64")
        df["tile_y"] = df["tile_y"].astype("float64")
        df["avg_lat_down_ms"] = df["avg_lat_down_ms"].astype("float64")
        df["avg_lat_up_ms"] = df["avg_lat_up_ms"].astype("float64")
        for int_col in ("avg_d_kbps", "avg_u_kbps", "avg_lat_ms", "tests", "devices"):
            df[int_col] = df[int_col].astype("int64")

        df["quarter"] = quarter
        df["quarter_date"] = quarter_date

        land_df = df.loc[df["quadkey"].isin(land_quadkeys)].reset_index(drop=True)
        land_df.to_sql(
            "stg_ookla_land",
            conn,
            if_exists="replace" if idx == 0 else "append",
            index=False,
            chunksize=50000,
        )
        chunks.append(land_df)
        quarter_stats.append(
            {
                "quarter": quarter,
                "raw_rows": raw_rows,
                "land_rows": len(land_df),
                "dropped_sea_foreign": raw_rows - len(land_df),
            }
        )

    conn.execute("CREATE INDEX IF NOT EXISTS idx_stg_ookla_quadkey ON stg_ookla_land (quadkey)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stg_ookla_quarter ON stg_ookla_land (quarter)")
    conn.commit()

    combined = pd.concat(chunks, ignore_index=True)
    land_total = len(combined)
    removed_pct = ((raw_total - land_total) / raw_total) * 100.0
    if removed_pct > 15.0:
        logger.warning(
            "Ookla sea/foreign clip removed %.2f%% (%d/%d rows)",
            removed_pct,
            raw_total - land_total,
            raw_total,
        )

    out_path = REFINED_DIR / "ookla_land_refined.parquet"
    combined.to_parquet(out_path, engine="pyarrow", index=False)

    audit = {
        "raw_rows": raw_total,
        "land_rows": land_total,
        "dropped_sea_foreign_rows": raw_total - land_total,
        "removed_pct": round(removed_pct, 4),
        "per_quarter": quarter_stats,
        "refined_path": str(out_path),
    }
    return combined, audit


def ingest_opencellid(
    admin0_gdf: gpd.GeoDataFrame,
    conn: sqlite3.Connection,
) -> tuple[pd.DataFrame, dict]:
    """Read headerless OpenCelliD MCC 510 dump, format UTC dates, clip to land, and stage to SQLite."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(
        OPENCELLID_RAW_PATH,
        compression="gzip",
        header=None,
        names=OPENCELLID_COLUMNS,
    )
    raw_rows = len(df)
    assert (df["mcc"] == 510).all(), "Unexpected MCC outside Indonesia (510)"

    for col in ("created", "updated"):
        df[col] = pd.to_datetime(df[col], unit="s", utc=True).dt.strftime("%Y-%m-%d")

    sub_admin0 = _subdivide_admin0(admin0_gdf)
    land_df = _clip_points_to_admin0(df, "lon", "lat", sub_admin0)
    land_rows = len(land_df)
    removed_pct = ((raw_rows - land_rows) / raw_rows) * 100.0
    if removed_pct > 5.0:
        logger.warning(
            "OpenCelliD sea/foreign clip removed %.2f%% (%d/%d rows)",
            removed_pct,
            raw_rows - land_rows,
            raw_rows,
        )

    land_df.to_sql("stg_opencellid", conn, if_exists="replace", index=False, chunksize=20000)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stg_ocid_net ON stg_opencellid (net)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stg_ocid_radio ON stg_opencellid (radio)")
    conn.commit()

    out_path = REFINED_DIR / "opencellid_land_refined.parquet"
    land_df.to_parquet(out_path, engine="pyarrow", index=False)

    audit = {
        "raw_rows": raw_rows,
        "land_rows": land_rows,
        "dropped_sea_foreign_rows": raw_rows - land_rows,
        "removed_pct": round(removed_pct, 4),
        "refined_path": str(out_path),
    }
    return land_df, audit


def ingest_kontur(conn: sqlite3.Connection) -> tuple[pd.DataFrame, dict]:
    """Load Kontur H3 res-8 population CSV, verify GPKG EPSG:3857 metadata, and stage to SQLite."""
    gpkg_info = pyogrio.read_info(KONTUR_GPKG_PATH)
    assert "3857" in str(gpkg_info.get("crs", "")), f"Unexpected Kontur CRS: {gpkg_info.get('crs')}"

    df = pd.read_csv(KONTUR_CSV_PATH)
    assert len(df) == 874919, f"Expected 874919 Kontur rows, got {len(df)}"
    assert int(df.isna().sum().sum()) == 0, "Unexpected nulls in Kontur CSV"
    pop_sum = float(df["population"].sum())
    assert abs(pop_sum - 277542182.0) < 1e-3, f"Unexpected Kontur pop sum: {pop_sum}"

    df.to_sql("stg_kontur_res8", conn, if_exists="replace", index=False, chunksize=50000)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stg_kontur_h3 ON stg_kontur_res8 (h3)")
    conn.commit()

    audit = {
        "rows": len(df),
        "population_sum": pop_sum,
        "gpkg_crs": str(gpkg_info.get("crs")),
        "gpkg_geometry_type": str(gpkg_info.get("geometry_type")),
        "gpkg_features": int(gpkg_info.get("features", -1)),
    }
    return df, audit
