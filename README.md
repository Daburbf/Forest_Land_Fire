# Deteksi dan Analisis Kuantitatif Sebaran Lahan Terbakar (Burn Scar) Menggunakan Citra Sentinel-2 L2A Berbasis Indeks dNBR dan Segmentasi Ambang Otomatis di Kabupaten Ketapang

Pipeline Pengolahan Citra Digital (PCD) reprodusibel — **Kelompok B10** (Program Studi Informatika, Institut Teknologi Kalimantan) — untuk deteksi dan analisis kuantitatif sebaran lahan terbakar (*burn scar*) di **Kabupaten Ketapang (Klaster Kecamatan Kendawangan), Kalimantan Barat** menggunakan citra **Copernicus Sentinel-2 Level-2A** (12 scene multi-tanggal, grid analitik 20 m `EPSG:32749`) dan data titik panas **NASA FIRMS VIIRS 375 m** (SNPP, NOAA-20, NOAA-21) periode Juli–Oktober 2026.

## Ringkasan Hasil Utama (Terverifikasi dari Data Aktual 2026)
- **AOI:** 20 × 20 km terpotong batas administrasi Kab. Ketapang (Kecamatan Kendawangan), luas **37.886,92 ha** (`Final_AOI_Ketapang_2026.geojson`).
- **Komposit Bebas Awan (11 Scene Sentinel-2 L2A):** Cakupan valid meningkat dari 54,0–74,5% (scene tunggal) menjadi **97,4%** (Juli), **92,0%** (Agustus), **74,5%** (September), dan **94,9%** (Oktober s.d. 1 November 2026). Pasangan utama pra–pasca (Juli → Oktober) mencakup **92,39%** AOI.
- **Kalibrasi Radiometrik Terverifikasi:** Deteksi otomatis offset BOA (`earthsearch:boa_offset_applied = True`, `offset = 0.0` pada COG Earth Search) menghasilkan nilai indeks spektral sesuai fisika hutan tropis: median NBR Juli **0,7030** (NDVI **0,8422**) turun ke median NBR Oktober **0,2418** (NDVI **0,3982**).
- **Area Terbakar Utama (Juli → Oktober 2026, Ambang Otsu = 0,4094 + Morfologi Opening/Closing):**
  - **MMU 6,25 ha (standar KLHK/SNI):** **15.527,52 ha** (**40,98%** AOI) pada **34 bercak terpisah** (bercak terbesar 12.900,96 ha).
  - **MMU 1,0 ha (skala detil kecamatan):** **15.798,08 ha** pada **138 bercak**.
  - **Unfiltered (setelah morfologi):** **15.858,16 ha** pada **279 bercak**.
- **Evolusi Bulanan (MMU 6,25 ha):** Juli–Agustus **591,68 ha** (13 bercak) → Agustus–September **1.129,68 ha** (5 bercak) → September–Oktober **9.233,04 ha** (55 bercak).
- **Validasi Spasial NASA FIRMS (Buffer 500 m):** **14.533 dari 15.299 hotspot (94,99%)** jatuh di dalam radius 500 m dari poligon area terbakar Sentinel-2; **30 dari 34 bercak (88,24%)** tervalidasi langsung oleh hotspot VIIRS.
- **Seleksi Fitur (Sub-CPMK-8):** Dari 15 fitur spektral kandidat, seleksi gabungan (Mutual Information, ANOVA F-score, RF Gini Importance, dan filter multikolinearitas $|r| > 0,90$) memilih **6 fitur non-redundan**: `RBR`, `dNDVI`, `B8A`, `NDVI_post`, `B12`, dan `B04`.
- **Evaluasi Baseline 200 Titik (5-Fold Spatial Block CV):**
  - Segmentasi Otsu + Morfologi: Precision `1,0000`, Recall `0,7900`, **F1 `0,8827`**, OA `89,5%`.
  - Ambang Literatur Key & Benson (`dNBR >= 0,27`): Precision `1,0000`, Recall `0,8500`, **F1 `0,9189`**, OA `92,5%`.
  - Random Forest (15 fitur): F1 `0,9899`, OA `99,0%`.
  - Random Forest (6 fitur terpilih): F1 `0,9800`, OA `98,0%` (pengurangan dimensi 60% dengan penurunan akurasi hanya 1%).

## Struktur Direktori
- `PCD_KARHUTLA_2026/run_pipeline.py` — Skrip utama pipeline end-to-end (reprodusibel penuh dari data mentah).
- `notebooks/PCD_Karhutla_Ketapang_Kalbar_2026_Colab.ipynb` — Notebook interaktif Google Colab / Jupyter.
- `PCD_KARHUTLA_2026/data/raw/` — Raster mentah Sentinel-2 L2A (11 scene) & CSV hotspot NASA FIRMS.
- `PCD_KARHUTLA_2026/data/processed/` — Komposit bebas awan 20 m (`GeoTIFF`).
- `PCD_KARHUTLA_2026/data/reference/` — Batas administrasi geoBoundaries & 200 titik baseline (`reference_samples.csv`).
- `PCD_KARHUTLA_2026/results/` — Raster indeks/masker (`rasters/`), poligon vektor (`vectors/`), tabel statistik (`tables/`), grafik 300 DPI (`figures/`), dan peta kartografis (`maps/`).
- `Documents/` — Proposal dan laporan teknis tugas besar.

## Cara Menjalankan
```bash
python PCD_KARHUTLA_2026/run_pipeline.py
```
Atau buka dan jalankan `notebooks/PCD_Karhutla_Ketapang_Kalbar_2026_Colab.ipynb` di Google Colab / Jupyter.

## Atribusi Data Resmi
- Contains modified Copernicus Sentinel data 2026.
- NASA Fire Information for Resource Management System (FIRMS) VIIRS 375 m Active Fire Data.
- Batas administrasi: geoBoundaries (`gbOpen/IDN/ADM1` & `ADM2`).
