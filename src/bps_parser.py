import re
import sqlite3
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from rapidfuzz import fuzz, process

from src.config import ADM1_TO_PULAU, BPS_RAW_DIR, IS_JAWA_PCODES, REFINED_DIR

# Tuple schema: (filename, skip_header_rows, value_columns)
BPS_PROVINCE_TABLES = [
    (
        "bps_desa_sinyal_internet_seluler_provinsi_2025_raw.xlsx",
        1,
        ["bps_desa_3g_2025", "bps_desa_25g_2025", "bps_desa_nosignal_2025", "bps_desa_4g5g_2025"],
    ),
    (
        "bps_desa_sinyal_internet_seluler_provinsi_2024_raw.xlsx",
        1,
        ["bps_desa_3g_2024", "bps_desa_25g_2024", "bps_desa_nosignal_2024", "bps_desa_4g5g_2024"],
    ),
    (
        "bps_desa_menara_bts_provinsi_2021_raw.xlsx",
        4,
        ["bps_desa_bts_urban_2021", "bps_desa_bts_rural_2021", "bps_desa_bts_2021"],
    ),
    (
        "bps_penduduk_akses_internet_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_penduduk_internet_urban_2025",
            "bps_pct_penduduk_internet_rural_2025",
            "bps_pct_penduduk_internet_2025",
        ],
    ),
    (
        "bps_penduduk_akses_internet_media_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_media_komputer_2025",
            "bps_pct_media_laptop_2025",
            "bps_pct_media_ponsel_2025",
            "bps_pct_media_lainnya_2025",
        ],
    ),
    (
        "bps_penduduk_telepon_seluler_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_penduduk_ponsel_urban_2025",
            "bps_pct_penduduk_ponsel_rural_2025",
            "bps_pct_penduduk_ponsel_2025",
        ],
    ),
    (
        "bps_sdg_5b1_telepon_genggam_provinsi_2025_raw.xlsx",
        3,
        ["bps_sdg_5b1_ponsel_2025"],
    ),
    (
        "bps_rumah_tangga_akses_internet_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_rt_internet_urban_2025",
            "bps_pct_rt_internet_rural_2025",
            "bps_pct_rt_internet_2025",
        ],
    ),
    (
        "bps_rumah_tangga_telepon_seluler_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_rt_ponsel_urban_2025",
            "bps_pct_rt_ponsel_rural_2025",
            "bps_pct_rt_ponsel_2025",
        ],
    ),
    (
        "bps_rumah_tangga_komputer_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_rt_komputer_urban_2025",
            "bps_pct_rt_komputer_rural_2025",
            "bps_pct_rt_komputer_2025",
        ],
    ),
    (
        "bps_konsumsi_telekomunikasi_rt_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_konsumsi_telko_rt_urban_2025",
            "bps_konsumsi_telko_rt_rural_2025",
            "bps_konsumsi_telko_rt_2025",
        ],
    ),
    (
        "bps_rt_pengeluaran_telekomunikasi_provinsi_2025_raw.xlsx",
        4,
        [
            "bps_pct_rt_pengeluaran_telko_urban_2025",
            "bps_pct_rt_pengeluaran_telko_rural_2025",
            "bps_pct_rt_pengeluaran_telko_2025",
        ],
    ),
    (
        "bps_sdg_441b_keterampilan_tik_provinsi_2025_raw.xlsx",
        3,
        ["bps_sdg_441b_tik_2025"],
    ),
]

# BPS uses 91/94 for Papua Barat/Papua while PUM swaps them (92/91); always roll up from Kode BPS.
BPS_TO_CODAB_ADM1 = {
    "91": "ID91",
    "92": "ID91",
    "94": "ID94",
    "95": "ID94",
    "96": "ID94",
    "97": "ID94",
}


def normalize_province_name(name: str) -> str:
    s = str(name).strip().upper()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\bKEP\.\s*", "KEPULAUAN ", s)
    s = re.sub(r"^DAERAH ISTIMEWA\s+", "DI ", s)
    return s.strip()


def _coerce_bps_number(value: object) -> float:
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    # BPS uses U+2013 en-dash for literal zero village counts and U+002D hyphen for missing/NA.
    if text == "\u2013":
        return 0.0
    if text in {"-", ""}:
        return np.nan
    return float(text.replace(",", ""))


def _read_xlsx_rows(path: Path) -> list[list[object]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.active
        return [list(row) for row in ws.iter_rows(values_only=True)]
    finally:
        wb.close()


def _load_sig_relasi(bps_dir: Path = BPS_RAW_DIR) -> pd.DataFrame:
    rows = _read_xlsx_rows(bps_dir / "bps_sig_kode_relasi_provinsi_2025_raw.xlsx")
    df = pd.DataFrame(rows[1:], columns=["no", "kode_bps", "nama_bps", "kode_pum", "nama_pum", "periode_bps", "periode_pum"])
    df["no"] = df["no"].astype(int)
    df["kode_bps"] = df["kode_bps"].astype(str).str.strip().str.zfill(2)
    df["kode_pum"] = df["kode_pum"].astype(str).str.strip().str.zfill(2)
    df["nama_bps"] = df["nama_bps"].astype(str).str.strip()
    df["nama_pum"] = df["nama_pum"].astype(str).str.strip()
    df["adm1_pcode"] = df["kode_bps"].map(lambda k: BPS_TO_CODAB_ADM1.get(k, f"ID{k}"))
    assert len(df) == 38, f"Expected 38 provinces in SIG relation table, got {len(df)}"
    return df


def _parse_province_table(
    path: Path,
    skip_header_rows: int,
    value_cols: list[str],
    sig_lookup: dict[str, str],
    sig_names: list[str],
) -> tuple[pd.DataFrame, list[dict]]:
    rows = _read_xlsx_rows(path)
    records: list[dict] = []
    match_logs: list[dict] = []

    for row in rows[skip_header_rows:]:
        raw_name = "" if not row or row[0] is None else str(row[0]).strip()
        upper_name = raw_name.upper()
        # Stop at INDONESIA / Keterangan so Footnote #3 mentioning Papua is never parsed as data.
        if not raw_name or upper_name == "INDONESIA" or upper_name.startswith("KETERANGAN"):
            break

        norm_name = normalize_province_name(raw_name)
        kode_bps = sig_lookup.get(norm_name)
        sort_score = fuzz.token_sort_ratio(norm_name, norm_name) if kode_bps else 0.0
        set_score = fuzz.token_set_ratio(norm_name, norm_name) if kode_bps else 0.0

        if kode_bps is None:
            best_match, sort_score, _ = process.extractOne(
                norm_name, sig_names, scorer=fuzz.token_sort_ratio
            )
            set_score = fuzz.token_set_ratio(norm_name, best_match)
            assert sort_score >= 85 and set_score >= 85, (
                f"Low RapidFuzz match for {raw_name!r} -> {best_match!r} "
                f"(sort={sort_score}, set={set_score})"
            )
            kode_bps = sig_lookup[best_match]
        else:
            raw_upper = raw_name.strip().upper()
            sort_score = float(fuzz.token_sort_ratio(raw_upper, norm_name))
            set_score = float(fuzz.token_set_ratio(raw_upper, norm_name))

        match_logs.append(
            {
                "table": path.name,
                "raw_name": raw_name,
                "kode_bps": kode_bps,
                "token_sort_ratio": round(sort_score, 2),
                "token_set_ratio": round(set_score, 2),
            }
        )
        record = {"kode_bps": kode_bps}
        for i, col in enumerate(value_cols, start=1):
            val = row[i] if i < len(row) else None
            record[col] = _coerce_bps_number(val)
        records.append(record)

    df = pd.DataFrame(records)
    assert len(df) == 38, f"{path.name}: expected 38 provinces, parsed {len(df)}"
    assert df["kode_bps"].nunique() == 38, f"{path.name}: duplicate province codes"
    return df, match_logs


def _parse_pelanggan_2023(bps_dir: Path = BPS_RAW_DIR) -> pd.DataFrame:
    rows = _read_xlsx_rows(bps_dir / "bps_pelanggan_telepon_jaringan_2023_raw.xlsx")
    parsed = [
        {"jenis_jaringan": str(r[0]).strip(), "jumlah_pelanggan_2023": int(_coerce_bps_number(r[1]))}
        for r in rows[3:]
        if r and r[0] is not None and str(r[0]).strip()
    ]
    return pd.DataFrame(parsed)


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))


def parse_and_save_bps(
    conn: sqlite3.Connection,
    bps_dir: Path = BPS_RAW_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Parse all 15 BPS files, verify 38/38 province resolution, roll up 38->34 COD-AB, and persist."""
    REFINED_DIR.mkdir(parents=True, exist_ok=True)
    sig_df = _load_sig_relasi(bps_dir)
    sig_lookup = {normalize_province_name(r["nama_bps"]): r["kode_bps"] for _, r in sig_df.iterrows()}
    sig_names = list(sig_lookup.keys())

    df38 = sig_df[["kode_bps", "nama_bps", "kode_pum", "nama_pum", "adm1_pcode"]].copy()
    df38["pulau"] = df38["adm1_pcode"].map(ADM1_TO_PULAU)

    all_matches: list[dict] = []
    for filename, skip_rows, val_cols in BPS_PROVINCE_TABLES:
        tbl_df, logs = _parse_province_table(bps_dir / filename, skip_rows, val_cols, sig_lookup, sig_names)
        df38 = df38.merge(tbl_df, on="kode_bps", how="left", validate="one_to_one")
        all_matches.extend(logs)

    for year in ("2025", "2024"):
        c_3g = f"bps_desa_3g_{year}"
        c_25g = f"bps_desa_25g_{year}"
        c_no = f"bps_desa_nosignal_{year}"
        c_4g = f"bps_desa_4g5g_{year}"
        c_tot = f"bps_total_desa_{year}"
        df38[c_tot] = df38[[c_3g, c_25g, c_no, c_4g]].sum(axis=1)
        df38[f"bps_pct_desa_4g5g_{year}"] = (df38[c_4g] / df38[c_tot]) * 100.0
        df38[f"bps_pct_desa_3g_{year}"] = (df38[c_3g] / df38[c_tot]) * 100.0
        df38[f"bps_pct_desa_25g_{year}"] = (df38[c_25g] / df38[c_tot]) * 100.0
        df38[f"bps_pct_desa_nosignal_{year}"] = (df38[c_no] / df38[c_tot]) * 100.0

    count_cols = [
        "bps_desa_3g_2025",
        "bps_desa_25g_2025",
        "bps_desa_nosignal_2025",
        "bps_desa_4g5g_2025",
        "bps_total_desa_2025",
        "bps_desa_3g_2024",
        "bps_desa_25g_2024",
        "bps_desa_nosignal_2024",
        "bps_desa_4g5g_2024",
        "bps_total_desa_2024",
    ]
    bts_2021_cols = ["bps_desa_bts_urban_2021", "bps_desa_bts_rural_2021", "bps_desa_bts_2021"]
    weighted_cols = [
        c
        for c in df38.columns
        if c.startswith(("bps_pct_", "bps_konsumsi_", "bps_sdg_")) and not c.startswith("bps_pct_desa_")
    ]

    rollup_rows: list[dict] = []
    for adm1_pcode, grp in df38.groupby("adm1_pcode", sort=True):
        row_out = {
            "adm1_pcode": adm1_pcode,
            "pulau": ADM1_TO_PULAU[adm1_pcode],
            "is_jawa": int(adm1_pcode in IS_JAWA_PCODES),
            "n_bps_provinces": len(grp),
        }
        for col in count_cols:
            row_out[col] = float(grp[col].sum())
        for year in ("2025", "2024"):
            tot = row_out[f"bps_total_desa_{year}"]
            row_out[f"bps_pct_desa_4g5g_{year}"] = (row_out[f"bps_desa_4g5g_{year}"] / tot) * 100.0
            row_out[f"bps_pct_desa_3g_{year}"] = (row_out[f"bps_desa_3g_{year}"] / tot) * 100.0
            row_out[f"bps_pct_desa_25g_{year}"] = (row_out[f"bps_desa_25g_{year}"] / tot) * 100.0
            row_out[f"bps_pct_desa_nosignal_{year}"] = (row_out[f"bps_desa_nosignal_{year}"] / tot) * 100.0
        for col in weighted_cols:
            row_out[col] = _weighted_mean(grp[col], grp["bps_total_desa_2025"])

        # 2021 BTS counts predate the 2022 Papua DOB split; use parent province (91/94) to prevent double-counting.
        parent_grp = grp[~grp["kode_bps"].isin({"92", "95", "96", "97"})]
        assert len(parent_grp) == 1, f"Expected single parent province for {adm1_pcode}"
        for col in bts_2021_cols:
            val = parent_grp[col].iloc[0]
            row_out[col] = float(val) if pd.notna(val) else np.nan
        rollup_rows.append(row_out)

    df34 = pd.DataFrame(rollup_rows)
    assert len(df34) == 34, f"Expected 34 COD-AB provinces, got {len(df34)}"

    pelanggan_2023_df = _parse_pelanggan_2023(bps_dir)

    p38_path = REFINED_DIR / "bps_provinsi_38_refined.parquet"
    p34_path = REFINED_DIR / "bps_provinsi_34_codab.parquet"
    df38.to_parquet(p38_path, engine="pyarrow", index=False)
    df34.to_parquet(p34_path, engine="pyarrow", index=False)

    df38.to_sql("ref_bps_provinsi_38", conn, if_exists="replace", index=False)
    df34.to_sql("ref_bps_provinsi_34", conn, if_exists="replace", index=False)
    pelanggan_2023_df.to_sql("ref_bps_pelanggan_2023", conn, if_exists="replace", index=False)
    sig_df.to_sql("ref_bps_sig_relasi", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bps38_kode ON ref_bps_provinsi_38 (kode_bps)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bps34_pcode ON ref_bps_provinsi_34 (adm1_pcode)")
    conn.commit()

    min_sort = min(m["token_sort_ratio"] for m in all_matches)
    min_set = min(m["token_set_ratio"] for m in all_matches)
    audit = {
        "tables_parsed": len(BPS_PROVINCE_TABLES) + 2,
        "provinces_38_count": len(df38),
        "provinces_34_count": len(df34),
        "total_province_table_matches": len(all_matches),
        "min_token_sort_ratio": min_sort,
        "min_token_set_ratio": min_set,
        "non_exact_raw_matches": [m for m in all_matches if m["token_sort_ratio"] < 100.0],
        "p38_path": str(p38_path),
        "p34_path": str(p34_path),
        "p34_columns": list(df34.columns),
    }
    return df38, df34, audit
