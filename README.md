# Analisis Pengaruh Kesenjangan Infrastruktur Seluler dan Kepadatan Populasi terhadap Risiko Zona Blankspot di Indonesia melalui Pipeline Data Wrangling Multi-Format Berbasis Uber H3

Proyek Akhir Mata Kuliah **Data Wrangling** (Semester Gasal 2026/2027), Program Studi S1 Sains Data, FMIPA Universitas Negeri Surabaya.

| Atribut | Keterangan |
| :--- | :--- |
| **Kelompok & Kelas** | Kelas 2025B, Kelompok 2 |
| **Anggota Tim** | 1. **Fathan Faqrurozi** (`25031554107`)<br>2. **Najwan Farhan Kusuma** (`25031554045`) |
| **Dosen Pengampu** | 1. Dr. Belgis Ainatul Iza, S.Si., M.Mat.<br>2. Dr. Heri Purnawan, S.Si., M.Si. |
| **Sifat Pemodelan** | Potret Spasial (*Spatial Nowcasting*) Periode 2025-2026 |
| **Stack Teknis Utama** | Python: Pandas (`pyarrow`), GeoPandas, SQLite (`sqlite3`), Uber H3 (`h3`), RapidFuzz, Pandera, Scikit-Learn, LightGBM, HDBSCAN, SHAP |

---

## Ringkasan Proyek & Temuan Kunci

Proyek ini mengintegrasikan **2.929.414 baris data terbuka unik** (100% Non-Kaggle) dari lima sumber lintas format ke dalam dua unit analisis seragam: grid heksagonal **Uber H3 Resolusi 6** (luas median 37,98 km2) dan **514 Kabupaten/Kota**. Fokus utamanya adalah memisahkan *uninhabited blankspot* dari *populated blankspot*, serta membedakan zona tanpa sinyal akibat ketiadaan BTS dari zona padat BTS yang mengalami kongesti kapasitas.

| Tahap / Metrik | Hasil Aktual Terverifikasi |
| :--- | :--- |
| **Volume Data Mentah** | 56 berkas data mentah (~1,20 GB pada `data/01_raw/`), 2.929.414 baris unik |
| **Unit Analisis Uber H3 Res-6** | 47.888 sel total: 21.117 terukur Ookla (`total_tests >= 5`), 26.768 berpenghuni MNAR, 3 sel BTS tanpa penduduk |
| **Basis Data Relasional** | `database/telecom_dw.sqlite` (461,20 MB), 16 tabel, 31 indeks, `PRAGMA integrity_check == 'ok'` |
| **Outlier Dua Lapis** | Lapis 1 membuang 84 galat fisik (`0 ms`) tanpa memakai IQR naif (`54 ms` / 94.380 baris); Lapis 2 mengisolasi 139 sel konsensus (`Isolation Forest & LOF`) di 82 Kab/Kota |
| **Jalur 1 Clustering** | **K-Means (k=4)** unggul atas GMM, HDBSCAN, dan Fuzzy C-Means (`Silhouette = 0,2995`, `DBI = 1,0333`, `CHI = 9.990,05` di H3; `Silhouette = 0,3765` di 508 Kab/Kota terukur) |
| **Jalur 2 Klasifikasi Anti-Kebocoran** | **Random Forest + Kalibrasi Platt** (`StratifiedGroupKFold` 5-lipatan provinsi, 26 prediktor non-Ookla): `PR-AUC = 0,6091` (`95% CI G=34: [0,4787; 0,7121]`), `ROC-AUC = 0,8572`, `F1 Positif = 0,5919`, `ECE-10 = 0,0097` |
| **Spatial Nowcasting (26.768 MNAR)** | Ekspektasi terkalibrasi **4,96 juta jiwa** berisiko (`53,77%` dari 9,23 juta jiwa; `95% CI [2,55; 9,11]` juta), tertinggi di Maluku & Papua (`80,35%`) |
| **Validasi Empiris Sparse (<5 Uji)** | Pada 5.045 sel bersampel `<5` pengujian di luar pelatihan, `73,06%` terbukti aktual *underperforming* (`PR-AUC = 0,8703`) |
| **Verifikasi Otomatis** | Seluruh **28/28 pengujian `pytest`** lulus |

---

## Struktur Direktori Proyek

```text
Data Wrangling_UAS_Internet/
├── data/
│   ├── 01_raw/                     # 5 subfolder data mentah asli (read-only, dipakai pipeline)
│   ├── 02_refined/                 # 7 berkas Parquet hasil cleaning & audit_missingness.json
│   └── 03_produced/                # Dataset siap analitik (Parquet/CSV), eda_figures/, modeling_figures/, maps/
├── database/
│   └── telecom_dw.sqlite           # Data warehouse relasional SQLite (16 tabel & 31 indeks)
├── dokumen/
│   ├── Laporan_Akhir_Project_Kelompok2_DataWrangling.pdf (.docx)
│   ├── Proposal_Project_Akhir_Kelompok2_DataWrangling.pdf (.docx)
│   ├── Template_Proposal_Project_Akhir_Mata_Kuliah.docx
│   └── catatan/                    # Spesifikasi proyek & skrip lisan presentasi (internal)
├── notebooks/
│   ├── Kelompok2_Pipeline_EndToEnd_DataWrangling.ipynb   # Notebook utama end-to-end (118 sel)
│   ├── 01_data_wrangling_eda.ipynb                       # Notebook khusus Bagian I (68 sel)
│   └── 02_clustering_classification_shap.ipynb           # Notebook khusus Bagian II (41 sel)
├── raw_data/                       # Salinan arsip mentah lokal (diuji test_wrangling.py)
├── src/                            # 13 modul Python modular (ingestion, bps_parser, cleaning, dll.)
├── tests/                          # 3 berkas pengujian pytest (28 test cases)
├── Presentasi_Kelompok2_DataWrangling.html               # Slide presentasi interaktif (21 slide)
├── Panduan_Pembelajaran_Kelompok2_DataWrangling.html     # Panduan belajar & 38 QnA persiapan sidang
└── requirements.txt                # Daftar dependensi Python
```

---

## Lima Sumber Data Terbuka (100% Non-Kaggle)

1. **Ookla Speedtest Mobile (`01_ookla_speedtest_mobile/`):** 7 kuartal berurutan (`2025_Q1` s.d. `2026_Q3`), 1.616.242 baris Parquet/CSV. Sumber performa jaringan aktual dan target klasifikasi `y`.
2. **OpenCelliD BTS Indonesia (`02_opencellid_bts_510/`):** 64.798 catatan menara seluler aktif (`MCC = 510`, CSV/CSV.GZ *headerless*). Sumber fitur infrastruktur fisik.
3. **BPS Statistik Telekomunikasi (`03_bps_statistik_telekomunikasi/`):** 15 tabel resmi Excel/CSV tahun 2021-2025 (550 baris unik, 38 provinsi + kode relasi SIG BPS 2025). Sumber indikator makro provinsi.
4. **HDX COD-AB Indonesia (`04_hdx_cod_ab_admin_boundaries/`):** Batas administratif resmi per Juni 2026 (`EPSG:4326`, Shapefile/CSV, 372.905 fitur Admin0-Admin4). Pemotongan daratan, resolusi 514 Kab/Kota, dan kunci `StratifiedGroupKFold`.
5. **Kontur Population H3 (`05_kontur_population_h3/`):** 874.919 sel heksagon H3 Resolusi 8 (CSV/GPKG `EPSG:3857`, agregat 277.542.182 jiwa). Pemisah wilayah berpenghuni dari lahan kosong.

---

## Cara Menjalankan Proyek (Windows PowerShell)

### 1. Menyiapkan Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Menjalankan Notebook Utama
Buka `notebooks/Kelompok2_Pipeline_EndToEnd_DataWrangling.ipynb` di JupyterLab / VS Code dengan kernel `.venv`:
- **Mode Cepat (`RUN_FROM_RAW = False`, `RUN_MODELING = False`):** Default bawaan. Memuat artefak tervalidasi di `data/02_refined/`, `data/03_produced/`, dan `database/telecom_dw.sqlite`, lalu menampilkan seluruh tabel audit, statistik EDA, visualisasi, dan validasi kontrak Pandera/SQLite.
- **Mode Regenerasi Penuh (`RUN_FROM_RAW = True`, `RUN_MODELING = True`):** Memproses ulang seluruh pipeline dari berkas mentah `data/01_raw/`, membangun ulang `database/telecom_dw.sqlite`, dan melatih ulang seluruh model *clustering*, klasifikasi, SHAP, dan *nowcasting*.

### 3. Menjalankan Pipeline CLI & Pengujian Otomatis
```powershell
# Jalankan orkestrator wrangling end-to-end (raw -> refined -> produced + SQLite)
.\.venv\Scripts\python.exe -m src.run_pipeline

# Jalankan seluruh 28 pengujian kontrak data, metrik, dan artefak
.\.venv\Scripts\pytest.exe -q
```

---

## Artefak Utama & Pembagian Kontribusi

* **Laporan Akhir (PDF):** `dokumen/Laporan_Akhir_Project_Kelompok2_DataWrangling.pdf`
* **Slide Presentasi (21 Slide):** `Presentasi_Kelompok2_DataWrangling.html` (tekan `S` untuk membuka naskah penyaji, `G` untuk melihat kisi seluruh slide, dan `Ctrl+P` untuk ekspor PDF 16:9)
* **Panduan Pembelajaran & 38 QnA Sidang:** `Panduan_Pembelajaran_Kelompok2_DataWrangling.html`
* **Peta Atlas Interaktif Luring (47.888 Sel H3):** `data/03_produced/maps/atlas_interaktif_h3_indonesia.html`

**Pembagian Peran Tim:**
* **Fathan Faqrurozi (`25031554107`):** Arsitektur pipeline modular (`ingestion.py`, `spatial_h3.py`, `outlier_scaling.py`, `validation.py`, `run_pipeline.py`), *chunking* Parquet PyArrow & staging SQLite, deteksi outlier dua lapis, jalur klasifikasi anti-leakage (`StratifiedGroupKFold` + kalibrasi Platt + TreeSHAP + *nowcasting* + *what-if*), dan dokumentasi teknis.
* **Najwan Farhan Kusuma (`25031554045`):** Akuisisi & QA lima sumber mentah, parser multi-header 15 tabel BPS & resolusi entitas 38->34 provinsi dan 522->514 Kab/Kota (`bps_parser.py`, `cleaning.py`), *benchmarking* 4 paradigma *clustering* (`clustering.py`), visualisasi peta H3 & Atlas HTML luring (`mapping.py`, `build_atlas_html.py`), serta kompilasi laporan PDF dan slide presentasi.
