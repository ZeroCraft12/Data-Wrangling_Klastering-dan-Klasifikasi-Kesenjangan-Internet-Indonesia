# Klastering dan Klasifikasi Kesenjangan Internet Indonesia

Proyek Data Wrangling & Modeling (Kelompok 2) untuk analisis, klastering, dan klasifikasi kesenjangan infrastruktur internet di Indonesia berbasis H3 hexagon dan batas administratif kabupaten/kota.

## Dataset (Raw Data)

File raw data berukuran besar (>100 MB, termasuk batas administratif shapefile & data populasi Kontur GPKG) tidak disimpan langsung di repositori GitHub. Silakan unduh melalui Google Drive berikut:

- **Google Drive Raw Data:** https://drive.google.com/drive/folders/1aCbPOQuwB7fcZSvf6xRIvhaINdg-dSJq?usp=sharing

Setelah diunduh, letakkan isi folder raw data ke dalam `data/01_raw/` untuk menjalankan pipeline dari awal.

## Struktur Direktori

- `src/` — Modul pipeline data wrangling, integrasi spasial H3, klastering, klasifikasi, audit anomali, dan pemetaan.
- `notebooks/` — Notebook end-to-end (`Kelompok2_Pipeline_EndToEnd_DataWrangling.ipynb`, dll.).
- `data/03_produced/` — Dataset hasil wrangling, metrik evaluasi, figur EDA & modeling, serta peta interaktif.
- `tests/` — Unit & integration tests (`pytest`).
- `dokumen/` — Dokumen proposal dan laporan proyek.

## Menjalankan Pipeline & Tes

```bash
pip install -r requirements.txt
pytest
```
