# Konteks Proyek Akhir Data Wrangling (Master Specification untuk AI Agent)

Dokumen ini adalah **sumber kebenaran utama (*single source of truth*)** yang merangkum seluruh spesifikasi akademis, audit data mentah aktual dari Google Drive, arsitektur *pipeline data wrangling*, strategi *outlier* dua lapis, metodologi pemodelan jalur ganda, hingga pedoman eksekusi bagi AI Agent untuk Proyek Akhir mata kuliah **Data Wrangling** (S1 Sains Data, FMIPA Universitas Negeri Surabaya — Semester Gasal 2026/2027).

## 1. Identitas Proyek, Tim, & Ketentuan Akademik

| Atribut | Spesifikasi Final |
| :--- | :--- |
| **Judul Resmi Proyek (Revisi Final)** | *Analisis Pengaruh Kesenjangan Infrastruktur Seluler dan Kepadatan Populasi terhadap Risiko Zona Blankspot di Indonesia melalui Pipeline Data Wrangling Multi-Format Berbasis Uber H3* |
| **Catatan Penyelarasan Judul** | Kata *"Analisis Pengaruh"* diwujudkan melalui dua tahap saling melengkapi tanpa mengubah rencana teknis: (1) pemetaan tipologi kesenjangan wilayah (*Clustering* 4 model) dan (2) pemodelan prediktif beserta kuantifikasi kontribusi fitur infrastruktur & populasi via **SHAP** (*Klasifikasi* 4 model). |
| **Mata Kuliah & Program Studi** | Data Wrangling — Semester Gasal 2026/2027, S1 Sains Data, FMIPA Universitas Negeri Surabaya |
| **Kelompok & Kelas** | Kelas 2025B — Kelompok 2 |
| **Anggota Tim** | 1. **Fathan Faqrurozi** (`25031554107`)<br>2. **Najwan Farhan Kusuma** (`25031554045`) |
| **Dosen Pengampu** | 1. Dr. Belgis Ainatul Iza, S.Si, M.Mat.<br>2. Dr. Heri Purnawan, S.Si., M.Si. |
| **Lini Masa & Sifat Prediksi** | **Potret Spasial (*Spatial Nowcasting*) Periode 2025–2026** (bukan peramalan deret waktu ke 2027/2028). Model memprediksi risiko pada wilayah belum terukur Ookla saat ini (misal area 3T MNAR) serta mendukung simulasi *what-if site planning*. |
| **Aturan Sumber Data** | **100% Non-Kaggle** (dilarang keras memakai Kaggle atau data *dummy*); mengintegrasikan **5 sumber data terbuka lintas format** dengan volume aktual **2.929.414 baris data unik** (**1,255 GB** di disk). |
| **Tenggat & Format Pengumpulan** | Unggah ke LMS SiDia paling lambat **H-2 sebelum pemaparan Minggu ke-15** (penalti terlambat: -10%). Dikemas dalam 1 file arsip (`.zip`/`.rar`) berformat `Kelompok2_25031554107_25031554045`. |
| **Format Pemaparan** | Maksimal 20 menit: **8 menit** presentasi slide + **10 menit** sesi tanya jawab & uji pemahaman teori/kode individu. |

### 1.1. Pembagian Tanggung Jawab Tim (Kontribusi Anggota — 15%)
Kedua anggota melakukan *code review* silang agar sama-sama menguasai alur *end-to-end* saat tanya jawab:
* **Fathan Faqrurozi (`25031554107`):** Arsitektur *pipeline* modular (`ingestion.py`, `spatial_h3.py`, `outlier_scaling.py`, `validation.py`, `run_pipeline.py`), penanganan *schema drift* Ookla di DuckDB/Polars, proyeksi Uber H3, deteksi outlier 2 lapis, jalur klasifikasi anti-*leakage* (`GroupKFold` + LightGBM/RF/LogReg/SVM + SHAP), serta dokumentasi teknis.
* **Najwan Farhan Kusuma (`25031554045`):** Akuisisi & audit QA 5 sumber data mentah (`sumber_data_raw.txt`), parser multi-header 15 tabel BPS & *entity resolution* 38 vs 34 provinsi (Regex + RapidFuzz + kode relasi SIG BPS), jalur *benchmarking clustering* (K-Means *baseline* vs HDBSCAN, GMM, Fuzzy C-Means), visualisasi peta heksagonal Uber H3 & choropleth Kab/Kota, serta kompilasi laporan PDF & slide PPT.

### 1.2. Lima Berkas Wajib Pengumpulan Akhir (LMS SiDia)
1. **Raw Data (`data/01_raw/`):** Data mentah asli apa adanya dari seluruh 5 sumber tanpa pembersihan dini.
2. **Source Code (`src/` & `notebooks/`):** Kode Python modular + Jupyter Notebook utuh dari *ingestion* hingga pemodelan.
3. **Clean Data (`data/03_produced/`):** Dataset analitik terintegrasi siap pakai (Parquet/CSV/DuckDB) yang lolos *data contract* Pandera.
4. **File Laporan (PDF):** Laporan lengkap seluruh tahapan, hasil, pembagian kontribusi, serta identitas (Nama, NIM, Kelas, Kelompok).
5. **File Presentasi (PPT):** Ringkasan padat untuk paparan 8 menit beserta identitas lengkap kelompok.

### 1.3. Rubrik Penilaian & Strategi Dominasi Skor (Total 100)

| No | Elemen Penilaian | Bobot | Strategi Kunci Proyek Ini |
| :---: | :--- | :---: | :--- |
| 1 | **Ide & Perencanaan Project** | 15% | Urgensi lokal nyata (sinyal lemot & *blankspot* RI), 100% Non-Kaggle, 5 sumber lintas format, dan **0 kompetitor** di kelas 2025INT/2025B/2025C. |
| 2 | **Proses Wrangling** | **35%** | **Prioritas utama.** 5 format heterogen, penanganan *schema drift* nyata, *out-of-core* DuckDB/Polars, Uber H3, RapidFuzz + kode relasi 38 vs 34 provinsi, audit MCAR/MAR/MNAR, outlier 2 lapis (IQR + IsoForest/LOF konsensus), `log1p + RobustScaler`, dan Pandera. |
| 3 | **Analisis Lanjutan** | 15% | Jalur ganda saling melengkapi: *benchmarking* 4 model *clustering* (K-Means vs HDBSCAN, GMM, FCM) + 4 model *klasifikasi* anti-*leakage* (`GroupKFold` provinsi) + interpretabilitas **SHAP**. |
| 4 | **Pemahaman Teori Individu** | 20% | Domain familiar (Mbps, latensi, BTS 4G, *blankspot*) dan seluruh terminologi selaras penuh dengan silabus Minggu 1–12. |
| 5 | **Kontribusi Anggota** | 15% | Pembagian modul terukur, *code review* silang, dan bukti riwayat kode yang jelas. |

## 2. Latar Belakang, Rumusan Masalah, Tujuan, & Diferensiasi

### 2.1. Latar Belakang & Urgensi Masalah
Transformasi layanan publik, pendidikan daring, ekonomi digital, dan UMKM di Indonesia bergantung erat pada kestabilan akses internet seluler. Namun, disparitas kualitas 4G/5G antara pusat perkotaan (terutama Pulau Jawa) dan wilayah pinggiran/3T masih tajam. Data yang dibutuhkan untuk memetakan persoalan ini terfragmentasi lintas format dan unit observasi: performa aktual pengguna (*crowd-measured*) berada di Ookla, lokasi fisik menara BTS di OpenCelliD, statistik penetrasi di tabel BPS, batas wilayah di HDX COD-AB, dan sebaran penduduk di Kontur Population H3.

Fragmentasi ini menyulitkan regulator (Komdigi/BAKTI) maupun operator seluler menjawab dua pembedaan operasional krusial:
1. **Membedakan *uninhabited blankspot* vs *populated blankspot*:** Kawasan hutan lindung/gunung tak berpenghuni vs permukiman padat penduduk yang belum terjangkau sinyal layak.
2. **Membedakan *blankspot* murni vs *congested urban*:** Wilayah tanpa sinyal karena ketiadaan menara BTS (butuh bangun menara baru) vs wilayah padat BTS tetapi kecepatan anjlok akibat beban pengguna berlebih (butuh *upgrade* kapasitas spektrum/backhaul).

### 2.2. Rumusan Masalah
1. Bagaimana merancang *pipeline data wrangling* modular dan reproduktif untuk mengintegrasikan 5 sumber data telekomunikasi dan spasial lintas format ke dalam dua unit analisis seragam (grid heksagonal **Uber H3** dan level Kabupaten/Kota)?
2. Bagaimana membedakan *measurement error* dari *natural outlier* (anomali jaringan nyata seperti kongesti berat atau zona 5G terisolasi) melalui strategi deteksi outlier dua lapis sebelum dan sesudah integrasi spasial?
3. Bagaimana tipologi klaster kesenjangan kualitas jaringan seluler di Indonesia berdasarkan *benchmarking* objektif antara **HDBSCAN**, **Gaussian Mixture Models (GMM)**, dan **Fuzzy C-Means (FCM)** terhadap *baseline* **K-Means**?
4. Seberapa besar pengaruh kesenjangan infrastruktur BTS, kepadatan populasi, dan indikator makro BPS terhadap risiko zona *blankspot*/*underperforming* ketika dimodelkan dengan klasifikasi **LightGBM** dan **Random Forest** berbasis validasi spasial `GroupKFold` yang bebas *data leakage*?

### 2.3. Tujuan Proyek
1. Membangun *pipeline* ETL & *data wrangling* modular berarsitektur **Raw → Refined → Produced** untuk memproses 2,92 juta entitas mentah lintas format secara efisien (*out-of-core*).
2. Menghasilkan **Clean Data Product** terintegrasi yang lolos pembersihan 2 lapis, penskalaan `log1p + RobustScaler`, dan validasi kontrak data otomatis (**Pandera**).
3. Memetakan 4 tipologi operasional jaringan seluler dan mengidentifikasi daftar wilayah anomali teknis di Indonesia melalui *benchmarking* 4 algoritma *clustering* dan isolasi konsensus *outlier*.
4. Mengembangkan model klasifikasi prediktif bebas *data leakage* berbasis `GroupKFold` per provinsi serta mengkuantifikasi pengaruh fitur infrastruktur dan populasi menggunakan **SHAP** sebagai alat bantu simulasi *site planning*.

### 2.4. Diferensiasi terhadap Kelompok Lain
Pemetaan progres kelas 2025INT, 2025B, dan 2025C menunjukkan kelompok lain terkonsentrasi pada tema sosial-ekonomi BPS standar, epidemiologi/lingkungan (DBD, karhutla, udara, COVID-19), finansial (IHSG, kurs, Bitcoin), serta esports/olahraga. **Belum ada satu pun kelompok yang menggarap sektor infrastruktur telekomunikasi spasial lintas format.**

## 3. Kesesuaian CPMK, Sub-CPMK (1–16), & Silabus Materi (Minggu 1–12)

| Cakupan Silabus / Sub-CPMK | Implementasi Konkret dalam Proyek |
| :--- | :--- |
| **Sub-CPMK 1–2** (Konsep dasar, jenis sumber, format) | Integrasi 5 format heterogen: Apache Parquet (`.parquet`), CSV/CSV.GZ, Excel/CSV multi-header BPS (`.xlsx`/`.csv`), Shapefile (`.shp.zip`), dan GeoPackage (`.gpkg`). |
| **Sub-CPMK 3–4** (Akuisisi API/Cloud & ekstraksi dokumen) | Penarikan dari AWS S3 publik (Ookla), API resmi OpenCelliD (`download_opencellid_510.py`), portal HDX & SIG BPS, serta parser tabel kompleks BPS (+ modul `pdfplumber` siap pakai bila PDF BPS pulih). |
| **Sub-CPMK 5** (Teknik integrasi data) | *Spatial intersection* batas daratan Indonesia, indeksasi heksagonal seragam **Uber H3** (`h3.cell_to_parent`), *spatial join* Kabupaten/Kota, dan *left join* ke indikator BPS. |
| **Sub-CPMK 6** (Penyimpanan basis data & lokal) | Penyimpanan raw *read-only* di `data/01_raw/` dan tabel *staging*/analitik di basis data **DuckDB** (`database/telecom_dw.duckdb`). |
| **Sub-CPMK 7** (Investigasi, *matching*, *formatting*) | Audit *missing values* (MCAR/MAR/MNAR), standardisasi ISO `YYYY-MM-DD`, konversi kbps→Mbps, reproyeksi CRS, Regex + **RapidFuzz** (*Token Sort/Set Ratio*) + kode relasi 38 vs 34 provinsi. |
| **Sub-CPMK 9–10** (Eksplorasi, korelasi, *group*, anomali) | *Split-Apply-Combine* (cek *Simpson's Paradox*), uji **Kolmogorov–Smirnov**, *heatmap* korelasi, deteksi anomali **Isolation Forest & LOF**, validasi **`GroupKFold`**, serta **Fuzzy C-Means**. |
| **Sub-CPMK 11** (Wrangling data volume besar) | Pemrosesan *out-of-core* / *lazy scan* atas 2,92 juta entitas menggunakan **DuckDB / Polars** agar hemat RAM. |
| **Sub-CPMK 12–16** (Pipeline & penyelesaian masalah) | Arsitektur modular (*Single Responsibility*), orkestrator `run_pipeline()`, validasi skema **Pandera**, dan *Assertion Validation*. |

## 4. Inventaris Lengkap & Audit Aktual 5 Sumber Data Mentah (Google Drive)

Seluruh berkas telah diunduh dan diverifikasi QA (SHA-256) pada folder Google Drive **`Dataset Data Wrangling_Klasifikasi dan Klastering Internet`** (`raw_data/` + `sumber_data_raw.txt`). Prinsip data mentah dijaga ketat: **100% Non-Kaggle, 0 data dummy, 0 pembersihan dini, dan 0 kolom metadata/URL disuntikkan ke file data.**

* **Total File di Disk:** **56 file valid** (10 file format asli sebesar **758,04 MB** + 46 file tabular CSV/XLSX sebesar **496,71 MB** = **1.254,75 MB / ~1,255 GB**).
* **Total Baris Data Unik Lintas Sumber:** **2.929.414 baris unik** (`1.616.242` Ookla + `64.798` OpenCelliD + `874.919` Kontur + `372.905` COD-AB + `550` BPS unik).

### 4.1. Ringkasan 5 Sumber Data Aktual

| No | Subfolder Drive (`raw_data/`) | Format & Jumlah File | Periode & Cakupan Aktual | Volume Aktual & Ukuran | Peran Analitis |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `01_ookla_speedtest_mobile/` | 7 `.parquet` + 7 `.csv` (14 file) | 7 kuartal berurutan: `2025_Q1` s.d. `2026_Q3` (`2026_Q4` belum rilis/404); BBox RI (`tile_y` [-11.42; 6.50], `tile_x` [94.89; 141.49]) | **1.616.242 baris** (209k–248k/kuartal); 86,93 MB Parquet / 420,56 MB CSV | Performa jaringan seluler aktual (*ground-truth*) & **sumber eksklusif target klasifikasi $y$**. |
| **2** | `02_opencellid_bts_510/` | 1 `.csv.gz` + 1 `.csv` (2 file) | Menara aktif 18 bulan terakhir (updated Mei 2025 – 18 Nov 2026); `MCC = 510` (100% Indonesia) | **64.798 sel** (LTE 60.799; GSM 2.133; UMTS 1.863; NR 3); 1,04 MB `.gz` / 5,09 MB `.csv` | Infrastruktur fisik BTS (kepadatan menara, rasio 4G/5G, 8 MNC operator, radius jangkauan). |
| **3** | `03_bps_statistik_telekomunikasi/` | 15 `.xlsx` + 14 `.csv` (29 file); PDF 0 bytes (terblokir *upstream*) | Tahun 2021–2025 (dominan 2024–2025); 38 Provinsi + INDONESIA + kode relasi BPS–PUM 2025 | **550 baris data unik** (605 baris mentah XLSX); 337,8 KB total | Konteks makro resmi pemerintah (sinyal desa, akses internet, kepemilikan ponsel, desa ber-BTS, kode relasi). |
| **4** | `04_hdx_cod_ab_admin_boundaries/` | 1 `.shp.zip` + 1 `.xlsx` + 7 `.csv` (9 file) | Pembaruan resmi **23 Juni 2026**; `GCS_WGS_1984`, UTF-8; 7 layer (admin0 s.d. admin4, lines, points) | **372.905 fitur** (admin0: 1, admin1: 34, admin2: 522, admin3: 7.069, admin4: 81.912); 497,63 MB `.zip` | 4 fungsi: potong laut/negara tetangga, jembatan *join* BPS, kunci **`GroupKFold`**, & batas peta Kab/Kota. |
| **5** | `05_kontur_population_h3/` | 1 `.gpkg` + 1 `.csv` (2 file) | Rilis terbaru `20231101`; `EPSG:3857`; grid heksagon H3 resolusi 8 (~400 m) | **874.919 sel H3** (populasi 1,0–39.656,0; agregat 277.542.182 jiwa; 0 null); 172,44 MB `.gpkg` | Beban permintaan demografis untuk memisahkan *uninhabited* vs *populated blankspot*. |

### 4.2. Skema Kolom Asli & 4 Temuan Audit Nyata (*Upstream Quirks*)
1. **Ookla Speedtest (`11 kolom asli`):** `quadkey`, `tile` (WKT), `tile_x`, `tile_y`, `avg_d_kbps`, `avg_u_kbps`, `avg_lat_ms`, `avg_lat_down_ms`, `avg_lat_up_ms`, `tests`, `devices`.
   * *Audit Nyata:* Terjadi ***schema drift* upstream** antara `2025_Q1`–`2026_Q1` (`string` & `int32`) dan `2026_Q2`–`2026_Q3` (`large_string` & `double`); terdapat **4.067–4.575 null/kuartal** pada `avg_lat_down_ms` dan **2.066–2.582 null/kuartal** pada `avg_lat_up_ms`; serta masih mencakup ubin perairan dan negara tetangga (Malaysia, Singapura, Timor Leste, PNG) akibat pemotongan *bounding box*.
2. **OpenCelliD (`14 kolom baku tanpa header`):** `radio`, `mcc`, `net`, `area`, `cell`, `unit`, `lon`, `lat`, `range`, `samples`, `changeable`, `created`, `updated`, `averageSignal`.
   * *Audit Nyata:* Berkas 100% *headerless* (baris pertama langsung data `LTE,510,11,...`); 0 sel kosong; `range` antara `500`–`29.535 m`; 8 kode MNC unik (`1, 9, 10, 11, 21, 22, 28, 89`); `changeable` (=1) dan `averageSignal` (=0) bersifat *deprecated*; `created`/`updated` berupa Unix timestamp detik.
3. **BPS Statistik Telekomunikasi (`15 tabel resmi`):** Mencakup `bps_sig_kode_relasi_provinsi_2025_raw.xlsx`, sinyal internet seluler desa (2024 & 2025), akses internet penduduk & RT (2025), kepemilikan ponsel & komputer (2025), konsumsi/pengeluaran telekomunikasi RT (2025), desa ber-BTS (2021), pelanggan telepon jaringan (2023), serta SDG 5.b.1 & 4.4.1.(b) (2025).
   * *Audit Nyata:* Memiliki 3–4 baris *multi-header* bertingkat, baris agregat `INDONESIA`, catatan kaki, dan tanda strip (`-`) pada 4 DOB Papua (tabel BTS 2021). Publikasi PDF tahunan BPS masih terblokir *upstream* (timeout 30s / HTTP 504 / SSO PST) sehingga secara transparan digantikan 15 tabel resmi XLSX/CSV; modul `pdfplumber` tetap disiapkan bila layanan PDF pulih.
4. **HDX COD-AB & Kontur Population (Ketidaksesuaian CRS & Jumlah Provinsi):**
   * *Audit Nyata:* Kontur memakai proyeksi `EPSG:3857` (meter) sedangkan COD-AB memakai `GCS_WGS_1984` (`EPSG:4326`). COD-AB memiliki **34 provinsi** (`idn_admin1`) dan **522 fitur `idn_admin2`** (termasuk entitas perairan/non-provinsi), sedangkan tabel BPS 2025 sudah menggunakan **38 provinsi** (termasuk 4 DOB Papua). Penyelarasan dilakukan secara resmi memakai `bps_sig_kode_relasi_provinsi_2025_raw.xlsx`.

## 5. Arsitektur Direktori & Pipeline Modular (*Raw → Refined → Produced*)

```text
project_root/
├── data/
│   ├── 01_raw/                     # 5 subfolder data mentah asli (read-only, tidak boleh diubah)
│   ├── 02_refined/                 # Hasil cleaning, standardisasi, CRS, & entity resolution per sumber
│   └── 03_produced/                # Dataset analitik terintegrasi (level H3 & Kab/Kota) + tabel anomali
├── database/
│   └── telecom_dw.duckdb           # Basis data analitik DuckDB untuk staging & kueri SQL
├── src/
│   ├── ingestion.py                # Lazy scan DuckDB/Polars, handle schema drift, header injection
│   ├── bps_parser.py               # Parser multi-header XLSX/CSV BPS (+ opsi pdfplumber PDF)
│   ├── cleaning.py                 # Audit MCAR/MAR/MNAR, Regex, RapidFuzz, pemetaan 38 vs 34 provinsi
│   ├── spatial_h3.py               # Reproyeksi CRS, spatial intersection RI, agregasi Uber H3 & Kab/Kota
│   ├── outlier_scaling.py          # Deteksi outlier 2 lapis (IQR + IsoForest/LOF konsensus) & RobustScaler
│   ├── validation.py               # Data Contract Pandera (14 kolom) & Assertion Validation
│   ├── clustering.py               # Benchmarking K-Means vs HDBSCAN, GMM, Fuzzy C-Means
│   ├── classification.py           # LightGBM, RF, LogReg, SVM + GroupKFold provinsi + SHAP
│   └── run_pipeline.py             # Orkestrator utama end-to-end
├── notebooks/                      # Eksplorasi, uji statistik, visualisasi peta H3, evaluasi model
└── reports/                        # Laporan PDF, grafik, peta interaktif, & slide presentasi
```

## 6. Rincian Teknis 6 Tahap Data Wrangling (Bobot 35%)

### Tahap 1 — Ingestion Out-of-Core & Penyimpanan Raw (`01_raw/` → DuckDB Staging)
* Pindai 7 file Parquet Ookla secara *lazy* dengan DuckDB (`read_parquet`) atau Polars disertai *explicit type casting* untuk menyeragamkan *schema drift* (`VARCHAR` & `DOUBLE`), lalu jalankan *spatial intersection* terhadap `idn_admin0` COD-AB untuk membuang ubin laut dan negara tetangga.
* Baca `opencellid_510_indonesia_raw.csv.gz` dengan menetapkan 14 nama kolom baku secara eksplisit dan verifikasi `mcc == 510`.
* Parse 15 tabel resmi BPS (menangani 3–4 baris *multi-header*, memisahkan baris `INDONESIA` dan catatan kaki, mengubah `-` menjadi `NaN`).
* Muat seluruh tabel *staging* ke `database/telecom_dw.duckdb` tanpa menyentuh file asli di `01_raw/`.

### Tahap 2 — Profiling & Audit Kualitas Data (Taksonomi MCAR / MAR / MNAR)
* Periksa tipe data, duplikasi kunci, serta statistik ringkas (*mean, median, IQR, skewness, kurtosis*).
* Klasifikasikan *missing values* (Rubin, 1976):
  * Kekosongan `avg_lat_down_ms`/`avg_lat_up_ms` pada sebagian ubin Ookla dan **sel heksagon berpenghuni (Kontur > 0) di wilayah 3T yang tidak memiliki catatan uji Ookla** diklasifikasikan sebagai **MNAR (*Missing Not at Random*)** karena alasan kosongnya berkaitan langsung dengan ketiadaan layanan/pengguna aktif. **Dilarang mengimputasi sel MNAR ini dengan rata-rata nasional** agar zona *blankspot* tidak hilang.
  * Kekosongan parsial pada indikator BPS (misal 4 DOB Papua pada tabel BTS 2021) dicatat untuk imputasi/pemetaan berbasis induk wilayah.

### Tahap 3 — Cleansing, Standardisasi, & Entity Resolution (`02_refined/`)
* **Waktu & Satuan:** Seragamkan periode kuartal Ookla & epoch Unix `created`/`updated` OpenCelliD ke ISO `YYYY-MM-DD`; konversi `avg_d_kbps` dan `avg_u_kbps` ke Mbps (`/ 1000.0`).
* **Geometri & Wilayah:** Reproyeksikan geometri Kontur dari `EPSG:3857` ke `EPSG:4326` (WGS84); saring fitur perairan/non-provinsi pada 522 fitur `idn_admin2` COD-AB.
* **Entity Resolution Administratif:** Bersihkan prefiks dengan Regex (`Kab.`, `Kabupaten`, `Kota Adm.`), jalankan **RapidFuzz** (`token_sort_ratio` & `token_set_ratio >= 85`), lengkapi dengan tabel koreksi manual khusus pasangan daerah kembar (`Kota Malang` vs `Kabupaten Malang`, `Kota Bekasi` vs `Kabupaten Bekasi`, dll.), serta selaraskan **38 provinsi BPS 2025 ↔ 34 provinsi COD-AB** menggunakan `bps_sig_kode_relasi_provinsi_2025_raw.xlsx`.
* **Imputasi Terukur:** Hapus baris koordinat rusak yang tidak bisa dipulihkan; gunakan `KNNImputer`/`IterativeImputer` atau median grup pulau hanya untuk nilai kosong parsial indikator BPS.

### Tahap 4 — Integrasi Spasial Uber H3 & Feature Engineering (`03_produced/`)
Data disatukan ke dalam **dua unit analitik**: (1) **Grid Heksagonal Uber H3 (Resolusi 6 atau 7)** untuk menghilangkan bias luas wilayah administratif (*MAUP*) dan menyamakan jarak ke 6 tetangga; serta (2) **Level Kabupaten/Kota (~514 wilayah)** via *spatial join* sentroid H3 ke `idn_admin2` + *left join* ke indikator BPS.

Agregasi populasi Kontur dilakukan langsung via hierarki **`h3.cell_to_parent(h3_res8, target_res)`**. Fitur rekayasa yang dibentuk:
* **Performa (dari Ookla — rata-rata tertimbang `tests`):** `avg_d_mbps`, `avg_u_mbps`, `avg_lat_ms`, `total_tests`, `total_devices`, `upload_download_ratio`.
* **Infrastruktur (dari OpenCelliD):** `bts_count`, `bts_density_per_km2`, `lte_count`, `nr_5g_count`, `legacy_2g3g_count`, `lte_plus_ratio` (proporsi 4G/5G), `operator_diversity` (jumlah MNC unik), `avg_bts_range_m`, `median_bts_range_m`.
* **Demografi & Beban (dari Kontur + OpenCelliD/Ookla):** `population_total`, `pop_per_bts` (dengan pengaman pembagian nol), `speed_per_bts`.
* **Konteks Makro (dari BPS):** persentase desa bersinyal 4G/5G, desa tanpa sinyal, akses internet penduduk/RT, kepemilikan ponsel.

### Tahap 5 — Strategi Deteksi & Penanganan Outlier 2 Lapis (3 Metode)
Penanganan outlier menggunakan **saring berjenjang antar-lapis** dan **konsensus bertingkat di Lapis 2**:

| Lapisan | Metode & Cara Kerja | Target Fitur | Contoh Kasus Nyata | Keputusan & Perlakuan Lanjutan |
| :--- | :--- | :--- | :--- | :--- |
| **Lapis 1: Univariat & Aturan Domain** *(Pra-Integrasi)* | **Domain Threshold + IQR** ($Q_1 - 1.5\times\text{IQR}$, $Q_3 + 1.5\times\text{IQR}$); menghindari Z-Score biasa karena data miring | Fitur tunggal per sumber (`range`, `avg_lat_ms`, `tests`, `lat`/`lon`) | BTS `range <= 0` atau `> 50.000 m`; latensi `0 ms` atau `> 10.000 ms` (*timeout*); koordinat luar RI; ubin `tests < 5` | **DI-DROP (Dihapus)** sebelum integrasi karena terbukti *measurement error* / *noise* teknis yang merusak agregasi. |
| **Lapis 2: Multivariat** *(Pasca-Integrasi H3)* | **Isolation Forest** (anomali global via panjang lintasan pohon acak) **+ Local Outlier Factor / LOF** (anomali lokal vs $k$ tetangga), `contamination` konservatif 1–5% + inspeksi manual | Kombinasi fitur (`avg_d_mbps`, `avg_u_mbps`, `avg_lat_ms`, `bts_density_per_km2`, `lte_plus_ratio`, `population_total`) | Wilayah padat BTS 4G tapi kecepatan sangat rendah & latensi tinggi (*kongesti berat*); atau zona non-Jawa BTS sedikit tapi 5G >150 Mbps | **JANGAN DI-DROP — Diisolasi (*Flagging*)** memakai konsensus bertingkat: **`is_anomaly_consensus` (`AND`)** sebagai temuan utama *high-confidence*, sambil menyimpan `flag_iforest` & `flag_lof` terpisah. |

**Aturan Penggunaan Hasil Isolasi Lapis 2 di Tahap Berikutnya:**
1. **Audit Teknis (Output):** Baris `is_anomaly_consensus == 1` diekspor ke tabel terpisah (`data/03_produced/anomali_jaringan_audit.csv`) untuk bahan bahasan laporan dan slide.
2. **Saat *Clustering*:** Baris tetap **ikut dimodelkan** menggunakan `log1p + RobustScaler` (dan dapat di-*cross-check* dengan label *noise* `-1` milik HDBSCAN).
3. **Saat *Klasifikasi*:** Baris tetap **ikut dilatih dan diuji** (model pohon tahan *outlier* & merepresentasikan kondisi lapangan riil), **TETAPI kolom `is_anomaly_consensus`, `flag_iforest`, dan `flag_lof` DILARANG KERAS dimasukkan sebagai fitur prediktor $X$** karena ketiganya dihitung menggunakan kolom performa Ookla (memasukkannya akan menyebabkan *data leakage*).

### Tahap 6 — Scaling, Data Contract Pandera, & Eksplorasi Statistik
* **Transformasi & Scaling:** Terapkan `log1p` pada fitur *heavy right-skewed* (`bts_count`, `population_total`, `avg_d_mbps`), lalu gunakan **`RobustScaler`** ($(x - \text{median}) / \text{IQR}$). **Alasan:** karena *natural outlier* Lapis 2 dipertahankan, `RobustScaler` mencegah nilai ekstrem kota metropolitan memampatkan skala variasi wilayah 3T (yang pasti terjadi bila memakai Min-Max Scaling).
* **Data Contract Pandera & Assertion Validation (`validation.py`):** Wajib memvalidasi 14 kolom kunci sebelum pemodelan (`h3_index` unik & tidak null; `adm1_pcode` & `adm2_pcode` valid; `avg_d_mbps > 0` & `avg_u_mbps > 0` pada sel terukur; `0 < avg_lat_ms <= 10000`; `bts_count >= 0`; `bts_density_per_km2 >= 0`; `0 <= lte_plus_ratio <= 1`; `operator_diversity >= 0`; `population_total >= 0`; `pop_per_bts >= 0`; `is_anomaly` $\in \{0,1\}$; `target_underperforming` $\in \{0,1\}$; 0 `NaN` pada fitur pemodelan).
* **Eksplorasi Statistik:** *Heatmap* korelasi Pearson & Spearman, uji distribusi **Kolmogorov–Smirnov** (Pulau Jawa vs Luar Jawa dan Urban vs Rural), serta analisis *Split-Apply-Combine* untuk memeriksa potensi **Simpson's Paradox** (korelasi jumlah BTS vs kecepatan di kawasan metropolitan padat akibat kongesti).

## 7. Metodologi Pemodelan Lanjutan (Jalur Ganda: Clustering + Klasifikasi)

**Prinsip Hubungan Kedua Jalur:** Jalur *Clustering* (*unsupervised*) dan *Klasifikasi* (*supervised*) **tidak diadu satu sama lain secara langsung** karena berbeda jenis tugas dan metrik. Evaluasi objektif dilakukan antar-model di dalam masing-masing jalur, lalu hasilnya **di-*cross-check* secara kualitatif** di tahap interpretasi akhir (memeriksa keselarasan wilayah berisiko tinggi hasil klasifikasi dengan klaster *Populated Blankspot* / *High-Latency Rural*).

### 7.1. Jalur 1 — Clustering (Benchmarking 4 Model untuk Segmentasi Tipologi)

| Peran | Algoritma | Alasan Pemilihan & Keunggulan | Level Eksekusi & Konfigurasi | Metrik Evaluasi |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | **K-Means** | Pembanding awal untuk membuktikan kelemahan asumsi klaster bulat, sensitivitas *outlier*, & *hard assignment* pada data *right-skewed*. | Grid H3 & Kab/Kota; seleksi $k$ via Elbow & Silhouette (`random_state` tetap) | Silhouette, DBI, CHI |
| **Model Utama 1** | **HDBSCAN** | Menangkap klaster berkepadatan bervariasi (kota padat vs 3T renggang) tanpa menebak $k$, dan otomatis menandai *noise* ke `-1` (konfirmasi IsoForest/LOF). | Grid Uber H3 (puluhan ribu sel); tuning `min_cluster_size` & `min_samples` | **DBCV** (khusus), Silhouette, DBI |
| **Model Utama 2** | **Gaussian Mixture Models (GMM)** | Klaster berbentuk elips (`covariance_type='full'`) mengikuti korelasi BTS–kecepatan; memberi probabilitas keanggotaan zona transisi. | Grid H3 & Kab/Kota; seleksi $k$ objektif via kurva minimum **BIC/AIC** | **BIC, AIC**, Silhouette, DBI, CHI |
| **Model Utama 3** | **Fuzzy C-Means (FCM)** | *Soft clustering* (derajat keanggotaan $\mu_{ij}$) untuk zona abu-abu menuju *blankspot*; selaras langsung dengan silabus Minggu 10. | Level Kab/Kota (~514) & sampel H3; eksponen *fuzziness* $m = 2.0$ | **FPC** (>0,5), Silhouette, DBI, CHI |

**Target 4 Tipologi Operasional Wilayah:**
1. ***High-Speed Metro*** (kecepatan tinggi, latensi rendah, BTS & rasio 4G/5G tinggi → pemeliharaan & ekspansi 5G).
2. ***Congested Urban*** (BTS & populasi tinggi, tapi kecepatan rendah & latensi tinggi → *upgrade* kapasitas spektrum/backhaul).
3. ***High-Latency Rural / Transitional*** (BTS sedang–rendah, performa fluktuatif → modernisasi 2G/3G ke 4G/LTE).
4. ***Populated Blankspot / Critical Deficit*** (populasi signifikan, namun BTS minim/absen & performa buruk → prioritas utama pembangunan menara baru).

### 7.2. Jalur 2 — Klasifikasi (Prediksi Risiko Zona *Underperforming* & Kuantifikasi Pengaruh)

#### Protokol Wajib Anti-*Circular Logic* & Anti-*Data Leakage*
1. **DILARANG KERAS** memakai label hasil *Clustering* sebagai target klasifikasi ($y$).
2. **Pemisahan Mutlak Sumber $X$ dan $y$:**
   * **Target ($y$):** Dibentuk **100% dari ambang batas objektif performa Ookla** (`1` = *Underperforming / Berisiko*, `0` = *Memadai / Layak*).
   * **Fitur Prediktor ($X$):** **Hanya** berasal dari **OpenCelliD** (`bts_density_per_km2`, `lte_plus_ratio`, `operator_diversity`, `avg_bts_range_m`, komposisi radio 2G/3G/4G/5G), **Kontur Population** (`population_total`, `pop_per_bts`), **Spasial** (pulau, luas wilayah), dan **BPS** (penetrasi internet, sinyal desa). **Seluruh kolom performa Ookla (`avg_d_kbps/mbps`, `avg_u_kbps/mbps`, `avg_lat_ms`) dan seluruh flag anomali Lapis 2 WAJIB dikeluarkan dari $X$.**
3. **Validasi Spasial Anti-Leakage:** Gunakan **`GroupKFold` berbasis Provinsi (`adm1_pcode`)** agar sel H3 bertetangga dalam satu provinsi tidak terpecah antara data latih dan data uji (*spatial autocorrelation leakage*).
4. **Perbandingan 4 Model:** Model utama **LightGBM** & **Random Forest** dibandingkan melawan *baseline* **Logistic Regression** & **SVM** (kernel RBF pada fitur `RobustScaler`).
5. **Class Imbalance, Evaluasi, & SHAP:** Terapkan `class_weight='balanced'` + *threshold tuning* di dalam *fold* pelatihan. Evaluasi memakai **F1-Score (Macro & kelas positif)**, **PR-AUC**, **ROC-AUC**, dan *Confusion Matrix*. Gunakan **SHAP (*SHapley Additive exPlanations*)** pada model terbaik untuk mengkuantifikasi seberapa besar pengaruh masing-masing variabel infrastruktur & populasi terhadap risiko *blankspot* (sekaligus simulasi *what-if site planning*).

## 8. Empat Luaran Fungsional Proyek
1. **Peta Tipologi & Prioritas Wilayah (Clustering):** Peta heksagonal Uber H3 & peta choropleth Kab/Kota membedakan kebutuhan bangun BTS baru (*Populated Blankspot*) vs *upgrade* kapasitas (*Congested Urban*).
2. **Model Prediksi & Analisis Pengaruh SHAP (Klasifikasi):** Model tervalidasi `GroupKFold` untuk memprediksi risiko wilayah belum terukur Ookla (2025–2026) serta simulasi *site planning*.
3. **Daftar Wilayah Anomali Teknis (Outlier Konsensus):** Tabel sel H3 & Kab/Kota berlabel `is_anomaly_consensus == 1` untuk audit teknis lapangan.
4. **Clean Data Product Tervalidasi:** Dataset siap pakai + *source code* modular `run_pipeline()` + 56 berkas *raw data* + laporan PDF + slide PPT.

## 9. Daftar 15 Referensi Inti Terverifikasi (Anti-Halusinasi)

Seluruh referensi berikut telah diverifikasi keaslian judul, penulis, tahun, dan DOI/URL-nya:
1. Badan Pusat Statistik. *Statistik Telekomunikasi Indonesia 2023*. Katalog 8305002, No. Publikasi 06300.24009, ISSN 2476-9134. Jakarta: BPS, 2024. https://www.bps.go.id/id/publication/2024/08/30/f4b846f397ea452bdc2178b3
2. R. Gallardo & B. Whitacre. An unexpected digital divide? A look at internet speeds and socioeconomic groups. *Telecommunications Policy*, 48(6): 102777, 2024. https://doi.org/10.1016/j.telpol.2024.102777
3. N. Gozzi, N. Comini, & N. Perra. Bridging the digital divide: Mapping internet connectivity evolution, inequalities, and resilience in six Brazilian cities. *EPJ Data Science*, 13(1): 69, 2024. https://doi.org/10.1140/epjds/s13688-024-00508-8
4. U. Paul, J. Liu, M. Gu, A. Gupta, & E. Belding. The Importance of Contextualization of Crowdsourced Active Speed Test Measurements. *ACM IMC '22*: 274–289, 2022. https://doi.org/10.1145/3517745.3561441
5. A. Brunello, A. Dalla Torre, P. Gallo, D. Gubiani, A. Montanari, & N. Saccomanno. Crowdsourced Reconstruction of Cellular Networks to Serve Outdoor Positioning: Modeling, Validation and Analysis. *Sensors*, 23(1): 352, 2023. https://doi.org/10.3390/s23010352
6. H. Wickham. Tidy Data. *Journal of Statistical Software*, 59(10): 1–23, 2014. https://doi.org/10.18637/jss.v059.i10
7. I. Brodsky. H3: Uber's Hexagonal Hierarchical Spatial Index. *Uber Engineering*, 2018. https://www.uber.com/blog/h3/
8. M. Raasveldt & H. Mühleisen. DuckDB: an Embeddable Analytical Database. *ACM SIGMOD '19*: 1981–1984, 2019. https://doi.org/10.1145/3299869.3320212
9. F. T. Liu, K. M. Ting, & Z.-H. Zhou. Isolation Forest. *IEEE ICDM 2008*: 413–422, 2008. https://doi.org/10.1109/ICDM.2008.17
10. M. M. Breunig, H.-P. Kriegel, R. T. Ng, & J. Sander. LOF: Identifying Density-Based Local Outliers. *ACM SIGMOD Record*, 29(2): 93–104, 2000. https://doi.org/10.1145/342009.335388
11. R. J. G. B. Campello, D. Moulavi, & J. Sander. Density-Based Clustering Based on Hierarchical Density Estimates. *PAKDD 2013*, LNCS 7819: 160–172, 2013. https://doi.org/10.1007/978-3-642-37456-2_14
12. J. C. Bezdek. *Pattern Recognition with Fuzzy Objective Function Algorithms*. New York: Plenum Press, 1981. https://doi.org/10.1007/978-1-4757-0450-1
13. G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, & T.-Y. Liu. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*, 30: 3149–3157, 2017.
14. L. Breiman. Random Forests. *Machine Learning*, 45(1): 5–32, 2001. https://doi.org/10.1023/A:1010933404324
15. D. R. Roberts dkk. Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8): 913–929, 2017. https://doi.org/10.1111/ecog.02881

## 10. Pedoman Kerja Wajib untuk AI Agent
1. **100% Non-Kaggle & Read-Only Raw:** Jangan pernah menggunakan dataset Kaggle, membuat data sintetis/dummy, atau memodifikasi file di `01_raw/`.
2. **Jangan Memalsukan Angka:** Seluruh angka statistik, jumlah baris hasil olahan, skor evaluasi model, dan nilai SHAP wajib berasal murni dari eksekusi kode pada data aktual.
3. **Tegakkan Anti-Leakage Mutlak:** Jangan pernah memasukkan kolom performa Ookla (`avg_d_*`, `avg_u_*`, `avg_lat_*`) maupun kolom flag outlier Lapis 2 (`is_anomaly*`, `flag_*`) ke dalam fitur prediktor $X$ klasifikasi, dan jangan pernah memakai label *clustering* sebagai target $y$.
4. **Tangani Kendala Nyata Upstream:** Pastikan kode secara eksplisit menangani *schema drift* Ookla (`2026_Q2`), *headerless CSV* OpenCelliD, multi-header BPS, reproyeksi `EPSG:3857 → EPSG:4326` Kontur, filter perairan `idn_admin2`, dan pemetaan 38 vs 34 provinsi via `bps_sig_kode_relasi_provinsi_2025_raw.xlsx`.
5. **Konsistensi Terminologi Silabus:** Gunakan istilah baku perkuliahan di komentar kode, laporan, dan slide (*Raw–Refined–Produced*, MCAR/MAR/MNAR, *Token Set Ratio*, *Split-Apply-Combine*, *Simpson's Paradox*, *Kolmogorov–Smirnov*, *GroupKFold*, *Isolation Forest/LOF*, *Fuzzy C-Means*, *Assertion Validation*).
