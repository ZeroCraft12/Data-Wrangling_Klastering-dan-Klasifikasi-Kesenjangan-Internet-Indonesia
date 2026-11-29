import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from src.bps_parser import normalize_province_name
from src.config import (
    ADM1_TO_PULAU,
    IS_JAWA_PCODES,
    LAYER1_MAX_BTS_RANGE_M,
    LAYER1_MAX_LATENCY_MS,
    NON_ADMIN2_PCODES,
    OOKLA_MIN_TOTAL_TESTS,
    REFINED_DIR,
)


def _iqr_fence_stats(series: pd.Series) -> dict:
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    above = int((clean > upper).sum())
    below = int((clean < lower).sum())
    return {
        "q1": round(q1, 4),
        "median": round(float(clean.median()), 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "linear_lower": round(lower, 4),
        "linear_upper": round(upper, 4),
        "n_below_linear": below,
        "n_above_linear": above,
        "pct_above_linear": round((above / len(clean)) * 100.0, 4) if len(clean) else 0.0,
    }


def clean_codab_admin2(admin2_gdf: gpd.GeoDataFrame, conn: sqlite3.Connection) -> gpd.GeoDataFrame:
    """Drop 8 non-administrative water/forest polygons, flag municipalities via pcode, and persist."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    raw_count = len(admin2_gdf)
    clean = admin2_gdf[~admin2_gdf["adm2_pcode"].isin(NON_ADMIN2_PCODES)].copy().reset_index(drop=True)
    assert len(clean) == 514, f"Expected 514 valid admin2 units from {raw_count}, got {len(clean)}"

    # Last two digits >= 71 mark municipalities (Kota); avoids misclassifying Kab. Kota Baru (ID6302).
    clean["is_kota"] = (clean["adm2_pcode"].str.slice(-2).astype(int) >= 71).astype(int)
    clean["is_jawa"] = clean["adm1_pcode"].isin(IS_JAWA_PCODES).astype(int)
    clean["pulau"] = clean["adm1_pcode"].map(ADM1_TO_PULAU)

    out_path = REFINED_DIR / "codab_admin2_514.parquet"
    clean.to_parquet(out_path, index=False)

    non_geom = pd.DataFrame(clean.drop(columns=["geometry"]))
    non_geom.to_sql("ref_codab_admin2", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_codab2_pcode ON ref_codab_admin2 (adm2_pcode)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_codab2_adm1 ON ref_codab_admin2 (adm1_pcode)")
    conn.commit()
    return clean


def verify_entity_resolution(
    admin1_gdf: gpd.GeoDataFrame,
    admin2_clean_gdf: gpd.GeoDataFrame,
    bps38_df: pd.DataFrame,
    bps34_df: pd.DataFrame,
) -> dict:
    """Verify 38->34 provincial resolution and 26 Kab/Kota twin-pair disambiguation."""
    codab_pcodes = set(admin1_gdf["adm1_pcode"])
    bps34_pcodes = set(bps34_df["adm1_pcode"])
    assert codab_pcodes == bps34_pcodes and len(codab_pcodes) == 34

    parent_bps = bps38_df[~bps38_df["kode_bps"].isin({"92", "95", "96", "97"})].copy()
    merged_prov = admin1_gdf[["adm1_pcode", "adm1_name"]].merge(
        parent_bps[["adm1_pcode", "nama_bps"]], on="adm1_pcode", how="inner"
    )
    assert len(merged_prov) == 34

    prov_scores = []
    for _, row in merged_prov.iterrows():
        c_norm = normalize_province_name(row["adm1_name"])
        b_norm = normalize_province_name(row["nama_bps"])
        s_sort = float(fuzz.token_sort_ratio(c_norm, b_norm))
        s_set = float(fuzz.token_set_ratio(c_norm, b_norm))
        assert s_sort >= 85.0 and s_set >= 85.0, f"Province mismatch: {row['adm1_name']} vs {row['nama_bps']}"
        prov_scores.append((s_sort, s_set))

    tmp = admin2_clean_gdf[["adm1_pcode", "adm2_pcode", "adm2_name", "is_kota"]].copy()
    tmp["base_name"] = np.where(
        tmp["is_kota"] == 1,
        tmp["adm2_name"].str.replace(r"^Kota\s+", "", regex=True).str.strip(),
        tmp["adm2_name"].str.strip(),
    )

    twin_pairs = []
    for base_name, grp in tmp.groupby("base_name"):
        if len(grp) > 1:
            kotas = grp[grp["is_kota"] == 1]
            kabs = grp[grp["is_kota"] == 0]
            assert len(kotas) == 1 and len(kabs) == 1, f"Unexpected twin structure for {base_name}"
            k_name = kotas["adm2_name"].iloc[0]
            b_name = kabs["adm2_name"].iloc[0]
            twin_pairs.append(
                {
                    "base_name": base_name,
                    "kab_pcode": kabs["adm2_pcode"].iloc[0],
                    "kab_name": b_name,
                    "kota_pcode": kotas["adm2_pcode"].iloc[0],
                    "kota_name": k_name,
                    "same_province": bool(kabs["adm1_pcode"].iloc[0] == kotas["adm1_pcode"].iloc[0]),
                    "token_sort_ratio": round(float(fuzz.token_sort_ratio(b_name.upper(), k_name.upper())), 2),
                    "token_set_ratio": round(float(fuzz.token_set_ratio(b_name.upper(), k_name.upper())), 2),
                }
            )

    kotabaru_row = tmp[tmp["adm2_pcode"] == "ID6302"].iloc[0]
    assert kotabaru_row["is_kota"] == 0, "ID6302 (Kota Baru) must stay Kabupaten (is_kota=0)"

    return {
        "bps_38_matched_count": int(len(bps38_df)),
        "codab_34_matched_count": int(len(merged_prov)),
        "min_prov_token_sort_ratio": min(s[0] for s in prov_scores),
        "min_prov_token_set_ratio": min(s[1] for s in prov_scores),
        "admin2_valid_count": int(len(tmp)),
        "admin2_kota_count": int((tmp["is_kota"] == 1).sum()),
        "admin2_kab_count": int((tmp["is_kota"] == 0).sum()),
        "twin_pair_count": len(twin_pairs),
        "same_province_twin_pairs": sum(1 for p in twin_pairs if p["same_province"]),
        "cross_province_twin_pairs": sum(1 for p in twin_pairs if not p["same_province"]),
        "kotabaru_guard_pcode": "ID6302",
        "kotabaru_is_kota": int(kotabaru_row["is_kota"]),
        "sample_twin_pairs": twin_pairs[:5],
    }


def apply_layer1_ookla_cleaning(ookla_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Convert kbps->Mbps, log linear IQR traps, drop domain measurement errors, and deduplicate."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    df = ookla_df.copy()
    df["avg_d_mbps"] = df["avg_d_kbps"] / 1000.0
    df["avg_u_mbps"] = df["avg_u_kbps"] / 1000.0

    iqr_audit = {
        "avg_lat_ms": _iqr_fence_stats(df["avg_lat_ms"]),
        "avg_d_mbps": _iqr_fence_stats(df["avg_d_mbps"]),
        "avg_u_mbps": _iqr_fence_stats(df["avg_u_mbps"]),
        "tests": _iqr_fence_stats(df["tests"]),
        "note": (
            "Linear Q3+1.5*IQR on right-skewed avg_lat_ms would flag valid rural congestion; "
            "Layer 1 drops only domain measurement errors (<=0 or >10000 ms)."
        ),
    }

    bad_lat = (df["avg_lat_ms"] <= 0) | (df["avg_lat_ms"] > LAYER1_MAX_LATENCY_MS)
    bad_down = df["avg_d_kbps"] <= 0
    bad_up = df["avg_u_kbps"] <= 0
    bad_tests = df["tests"] <= 0
    drop_mask = bad_lat | bad_down | bad_up | bad_tests

    before_rows = len(df)
    tests_lt_5_before = int((df["tests"] < OOKLA_MIN_TOTAL_TESTS).sum())
    df = df.loc[~drop_mask].copy()
    after_domain_rows = len(df)

    df = df.drop_duplicates(subset=["quadkey", "quarter"], keep="first").reset_index(drop=True)
    dup_dropped = after_domain_rows - len(df)

    out_path = REFINED_DIR / "ookla_clean_refined.parquet"
    df.to_parquet(out_path, engine="pyarrow", index=False)

    audit = {
        "input_land_rows": before_rows,
        "output_clean_rows": len(df),
        "domain_dropped_rows": before_rows - after_domain_rows,
        "bad_lat_rows": int(bad_lat.sum()),
        "bad_down_rows": int(bad_down.sum()),
        "bad_up_rows": int(bad_up.sum()),
        "bad_tests_rows": int(bad_tests.sum()),
        "duplicate_rows_dropped": dup_dropped,
        "tile_quarters_with_tests_lt_5_kept_for_h3_agg": tests_lt_5_before,
        "linear_iqr_audit": iqr_audit,
        "refined_path": str(out_path),
    }
    return df, audit


def apply_layer1_opencellid_cleaning(bts_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Log linear IQR fences, drop out-of-range or invalid BTS records, and deduplicate cell keys."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    df = bts_df.copy()

    iqr_audit = {
        "range": _iqr_fence_stats(df["range"]),
        "samples": _iqr_fence_stats(df["samples"]),
    }

    bad_range = (df["range"] <= 0) | (df["range"] > LAYER1_MAX_BTS_RANGE_M)
    bad_coords = (
        df["lat"].isna()
        | df["lon"].isna()
        | (df["lat"] < -90.0)
        | (df["lat"] > 90.0)
        | (df["lon"] < -180.0)
        | (df["lon"] > 180.0)
    )
    drop_mask = bad_range | bad_coords

    before_rows = len(df)
    df = df.loc[~drop_mask].copy()
    after_domain_rows = len(df)

    df = df.sort_values("updated", ascending=False).drop_duplicates(
        subset=["radio", "mcc", "net", "area", "cell"], keep="first"
    ).reset_index(drop=True)
    dup_dropped = after_domain_rows - len(df)

    out_path = REFINED_DIR / "opencellid_clean_refined.parquet"
    df.to_parquet(out_path, engine="pyarrow", index=False)

    audit = {
        "input_land_rows": before_rows,
        "output_clean_rows": len(df),
        "domain_dropped_rows": before_rows - after_domain_rows,
        "bad_range_rows": int(bad_range.sum()),
        "bad_coord_rows": int(bad_coords.sum()),
        "duplicate_rows_dropped": dup_dropped,
        "linear_iqr_audit": iqr_audit,
        "refined_path": str(out_path),
    }
    return df, audit


def build_missingness_audit(
    ookla_land_df: pd.DataFrame,
    ookla_clean_df: pd.DataFrame,
    bts_clean_df: pd.DataFrame,
    kontur_df: pd.DataFrame,
    bps38_df: pd.DataFrame,
    bps34_df: pd.DataFrame,
    out_path: Path = REFINED_DIR / "audit_missingness.json",
) -> dict:
    """Compute column null counts across sources, classify MCAR/MAR/MNAR, and save JSON audit."""
    def _null_map(frame: pd.DataFrame) -> dict[str, dict]:
        n = len(frame)
        return {
            col: {"null_count": int(cnt), "null_pct": round((cnt / n) * 100.0, 4) if n else 0.0}
            for col, cnt in frame.isna().sum().items()
            if cnt > 0
        }

    bps38_papua_bts_nulls = int(
        bps38_df.loc[bps38_df["kode_bps"].isin({"92", "95", "96", "97"}), "bps_desa_bts_2021"]
        .isna()
        .sum()
    )
    bps34_dki_rural_cols = [c for c in bps34_df.columns if "_rural_" in c]
    bps34_dki_rural_nulls = int(
        bps34_df.loc[bps34_df["adm1_pcode"] == "ID31", bps34_dki_rural_cols].isna().sum().sum()
    )

    audit = {
        "sources": {
            "ookla_land": {
                "rows": len(ookla_land_df),
                "null_columns": _null_map(ookla_land_df),
                "mechanism": "MNAR",
                "note": "avg_lat_down_ms and avg_lat_up_ms are missing on single-phase/older clients; unmeasured populated cells in Step 2 are MNAR blankspots.",
            },
            "ookla_clean": {
                "rows": len(ookla_clean_df),
                "null_columns": _null_map(ookla_clean_df),
                "mechanism": "MNAR",
            },
            "opencellid_clean": {
                "rows": len(bts_clean_df),
                "null_columns": _null_map(bts_clean_df),
                "mechanism": "Complete (0 nulls)",
                "note": "unit=0, averageSignal=0, changeable=1 are upstream sentinel/deprecated fields.",
            },
            "kontur_res8": {
                "rows": len(kontur_df),
                "null_columns": _null_map(kontur_df),
                "mechanism": "Complete (0 nulls)",
            },
            "bps_provinsi_38": {
                "rows": len(bps38_df),
                "null_columns": _null_map(bps38_df),
                "papua_4dob_2021_bts_structural_nulls": bps38_papua_bts_nulls,
                "mechanism": "MAR (structural)",
                "note": "4 Papua DOBs lack 2021 BTS data (split occurred in 2022) and ID31 DKI Jakarta has no rural area.",
            },
            "bps_provinsi_34_codab": {
                "rows": len(bps34_df),
                "null_columns": _null_map(bps34_df),
                "dki_jakarta_rural_structural_nulls": bps34_dki_rural_nulls,
                "modeling_total_cols_null_count": int(
                    bps34_df[[c for c in bps34_df.columns if "_rural_" not in c]].isna().sum().sum()
                ),
                "mechanism": "MAR (structural rural-only on ID31; 0 nulls on all total/province-wide columns)",
            },
        }
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
