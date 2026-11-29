from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "01_raw"
REFINED_DIR = DATA_DIR / "02_refined"
PRODUCED_DIR = DATA_DIR / "03_produced"
EDA_FIGURES_DIR = PRODUCED_DIR / "eda_figures"
SQLITE_PATH = PROJECT_ROOT / "database" / "telecom_dw.sqlite"

OOKLA_RAW_DIR = RAW_DIR / "01_ookla_speedtest_mobile" / "parquet"
OPENCELLID_RAW_PATH = RAW_DIR / "02_opencellid_bts_510" / "opencellid_510_indonesia_raw.csv.gz"
BPS_RAW_DIR = RAW_DIR / "03_bps_statistik_telekomunikasi"
CODAB_ZIP_PATH = RAW_DIR / "04_hdx_cod_ab_admin_boundaries" / "indonesia_admin_boundaries_raw.shp.zip"
KONTUR_CSV_PATH = RAW_DIR / "05_kontur_population_h3" / "kontur_population_indonesia_raw.csv"
KONTUR_GPKG_PATH = RAW_DIR / "05_kontur_population_h3" / "kontur_population_indonesia_raw.gpkg"

OOKLA_QUARTERS = [
    ("2025_Q1", "2025-01-01"),
    ("2025_Q2", "2025-04-01"),
    ("2025_Q3", "2025-07-01"),
    ("2025_Q4", "2025-10-01"),
    ("2026_Q1", "2026-01-01"),
    ("2026_Q2", "2026-04-01"),
    ("2026_Q3", "2026-07-01"),
]

H3_RES = 6
OOKLA_MIN_TOTAL_TESTS = 5
UNDERPERFORMING_DOWNLOAD_MBPS = 20.0
UNDERPERFORMING_LATENCY_MS = 100.0
LAYER1_MAX_LATENCY_MS = 10000.0
LAYER1_MAX_BTS_RANGE_M = 50000.0
LAYER2_CONTAMINATION = 0.03
RANDOM_STATE = 42

OPENCELLID_COLUMNS = [
    "radio",
    "mcc",
    "net",
    "area",
    "cell",
    "unit",
    "lon",
    "lat",
    "range",
    "samples",
    "changeable",
    "created",
    "updated",
    "averageSignal",
]

NON_ADMIN2_PCODES = {
    "ID1288",
    "ID1388",
    "ID1688",
    "ID1888",
    "ID3288",
    "ID3388",
    "ID3399",
    "ID7188",
}

ADM1_TO_PULAU = {
    "ID11": "Sumatera",
    "ID12": "Sumatera",
    "ID13": "Sumatera",
    "ID14": "Sumatera",
    "ID15": "Sumatera",
    "ID16": "Sumatera",
    "ID17": "Sumatera",
    "ID18": "Sumatera",
    "ID19": "Sumatera",
    "ID21": "Sumatera",
    "ID31": "Jawa",
    "ID32": "Jawa",
    "ID33": "Jawa",
    "ID34": "Jawa",
    "ID35": "Jawa",
    "ID36": "Jawa",
    "ID51": "Bali & Nusa Tenggara",
    "ID52": "Bali & Nusa Tenggara",
    "ID53": "Bali & Nusa Tenggara",
    "ID61": "Kalimantan",
    "ID62": "Kalimantan",
    "ID63": "Kalimantan",
    "ID64": "Kalimantan",
    "ID65": "Kalimantan",
    "ID71": "Sulawesi",
    "ID72": "Sulawesi",
    "ID73": "Sulawesi",
    "ID74": "Sulawesi",
    "ID75": "Sulawesi",
    "ID76": "Sulawesi",
    "ID81": "Maluku & Papua",
    "ID82": "Maluku & Papua",
    "ID91": "Maluku & Papua",
    "ID94": "Maluku & Papua",
}

IS_JAWA_PCODES = {"ID31", "ID32", "ID33", "ID34", "ID35", "ID36"}

PANDERA_REQUIRED_14_COLS = [
    "h3_index",
    "adm1_pcode",
    "adm2_pcode",
    "avg_d_mbps",
    "avg_u_mbps",
    "avg_lat_ms",
    "bts_count",
    "bts_density_per_km2",
    "lte_plus_ratio",
    "operator_diversity",
    "population_total",
    "pop_per_bts",
    "is_anomaly",
    "target_underperforming",
]

LEAKAGE_FORBIDDEN_IN_X = {
    "avg_d_mbps",
    "avg_u_mbps",
    "avg_lat_ms",
    "avg_lat_down_ms",
    "avg_lat_up_ms",
    "total_tests",
    "total_devices",
    "quarters_observed",
    "upload_download_ratio",
    "speed_per_bts",
    "flag_iforest",
    "flag_lof",
    "is_anomaly_consensus",
    "is_anomaly",
    "target_underperforming",
    "is_measured_ookla",
    "is_populated_mnar",
    "iforest_score",
    "lof_score",
}

PREDICTOR_X_COLUMNS = [
    "has_bts",
    "bts_count",
    "bts_density_per_km2",
    "bts_per_1k_pop",
    "dist_nearest_bts_km",
    "lte_count",
    "nr_5g_count",
    "legacy_2g3g_count",
    "lte_plus_ratio",
    "operator_diversity",
    "population_total",
    "pop_density_per_km2",
    "h3_area_km2",
    "center_lat",
    "center_lon",
    "is_jawa",
    "is_kota",
    "bps_pct_desa_4g5g_2025",
    "bps_pct_desa_nosignal_2025",
    "bps_pct_penduduk_internet_2025",
    "bps_pct_rt_internet_2025",
    "bps_pct_penduduk_ponsel_2025",
    "bps_pct_rt_komputer_2025",
    "bps_konsumsi_telko_rt_2025",
    "bps_sdg_441b_tik_2025",
    "bps_desa_bts_2021",
]

CLUSTERING_FEATURES = [
    "avg_d_mbps",
    "avg_u_mbps",
    "avg_lat_ms",
    "has_bts",
    "bts_density_per_km2",
    "lte_plus_ratio",
    "dist_nearest_bts_km",
    "population_total",
]

assert set(PREDICTOR_X_COLUMNS).isdisjoint(LEAKAGE_FORBIDDEN_IN_X)
