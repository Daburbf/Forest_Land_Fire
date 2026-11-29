# Deteksi dan Analisis Area Terbakar Karhutla Kalimantan 2026 (Sentinel-2 L2A)

Proyek Tugas Besar Mata Kuliah **Pengolahan Citra Digital (PCD — 3 SKS)**, Program Studi Informatika, Fakultas Sains dan Teknologi Informasi, **Institut Teknologi Kalimantan (ITK)** — Semester Gasal 2026/2027 (Topik 01: Kebakaran Hutan dan Lahan Kalimantan).

---

## Rumusan Masalah Terukur
> **Berapa hektare area terbakar yang teridentifikasi di Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat antara Juli dan Oktober 2026, serta berapa jumlah bercak terbakar terpisah (*spatially disconnected burned patches*) yang terbentuk?**

---

## Ringkasan Temuan Kuantitatif Utama
- **Area Studi (AOI):** Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat (`[110.22, -2.05, 110.38, -1.89]`, `17,80 km × 17,69 km`, **`31.493,11 ha`**, `aoi/study_area.geojson`).
- **Citra Sentinel-2 L2A (`T49MDT`, `EPSG:32749`):** Pra-kebakaran `2026-07-09` (Sentinel-2B, awan AOI `0,00%`) dan Pasca-kebakaran `2026-10-02` (Sentinel-2C, awan AOI `0,82%`), diselaraskan ke grid `20 m` (`886 × 891` px, `0,04 ha/px`), kalibrasi BOA `DN / 10000` (`earthsearch:boa_offset_applied = True`), dan normalisasi antarwaktu PIF (`dNBR_offset = 0,0874`).
- **Metode Utama — Ambang Otsu Global (`dNBR_norm > 0,2195`, Morfologi 3×3, Bercak >= 1,0 ha):**
  - **`10.647,56 ha`** (`33,81%` AOI) pada **`114` bercak terpisah** (rerata `93,40 ha`, median `2,42 ha`, terbesar `7.841,56 ha`, terkecil `1,00 ha`).
  - Evaluasi 158 titik referensi: `Accuracy = 0,8228`, `Precision = 0,8730`, `Recall = 0,7333`, `F1 = 0,7971`, `IoU = 0,6627`.
- **Metode Pembanding — Ambang Adaptif Lokal Gaussian (`sigma=25, C=0,05`):**
  - **`5.340,80 ha`** (`16,96%` AOI) pada **`242` bercak terpisah** (terbesar `802,52 ha`).
  - Evaluasi 158 titik referensi: `Accuracy = 0,8354`, `Precision = 1,0000`, `Recall = 0,6533`, `F1 = 0,7903`, `IoU = 0,6533`.
- **Bonus ML Opsional — Random Forest (`300` pohon, `14` fitur, Validasi Blok Spasial 4×4):**
  - **`5.850,28 ha`** (`18,58%` AOI) pada **`203` bercak terpisah**.
  - Evaluasi 44 sampel blok uji spasial terpisah (`B00, B01, B11, B31, B32`): **Random Forest** (`IoU = 0,9500`, `F1 = 0,9744`, `Acc = 0,9773`) vs **Otsu** (`IoU = 0,5909`, `F1 = 0,7429`) vs **Adaptif** (`IoU = 0,5500`, `F1 = 0,7097`).

---

## Dua Algoritma Inti Ditulis Mandiri (*From Scratch*)
1. **Otsu Thresholding (`src/segmentation.py` — `otsu_threshold_scratch`):** Memaksimalkan varians antar-kelas $\sigma_B^2(t)$ dari histogram; terverifikasi identik terhadap `skimage.filters.threshold_otsu` (`0,2195` vs `0,2195`, selisih `0,000000`).
2. **GLCM & 5 Fitur Tekstur Haralick (`src/feature_extraction.py` — `glcm_scratch`, `glcm_props_scratch`):** Matriks ko-okurensi simetris ternormalisasi serta `contrast, dissimilarity, homogeneity, energy, correlation`; terverifikasi terhadap `skimage.feature.graycomatrix`/`graycoprops` (selisih maksimum `5,55e-13`).

---

## Struktur Repositori

```text
Forest_Land_Fire_PCD/
├── .gitignore
├── README.md
├── DATA_SOURCES.md
├── requirements.txt
├── aoi/
│   └── study_area.geojson                    # Poligon AOI Kecamatan Matan Hilir Selatan
├── metadata/
│   └── scene_inventory.csv                   # Inventaris resmi scene Sentinel-2 L2A
├── data/
│   ├── raw/                                  # 14 GeoTIFF Sentinel-2 L2A asli (~40,95 MB)
│   │   ├── pre_20260709/
│   │   └── post_20261002/
│   └── reference/
│       └── reference_samples.csv             # 158 titik referensi blok spasial 4x4
├── src/
│   ├── __init__.py
│   ├── acquisition.py                        # Tahap 1: Akuisisi & auto-download COG Colab
│   ├── exploration.py                        # Tahap 2: Eksplorasi statistik, SCL, grafik
│   ├── preprocessing.py                      # Tahap 3: Harmonisasi 20 m, kalibrasi, masking SCL
│   ├── segmentation.py                       # Tahap 4: NBR/dNBR, Otsu mandiri, Adaptif, Morfologi, CCL
│   ├── feature_extraction.py                 # Tahap 5: Fitur bentuk, spektral, GLCM mandiri
│   ├── representation.py                     # Tahap 6: Kontur, Kode Rantai Freeman, peta kartografis
│   └── evaluation.py                         # Tahap 7 & 8: Evaluasi 158 sampel, kasus gagal, Bonus RF
└── notebooks/
    └── Forest_Land_Fire_PCD_2026.ipynb       # Notebook utama 10 bagian (00–09), Colab-ready
```

---

## Cara Menjalankan

### Opsi 1 — Google Colab via GitHub (Disarankan)
1. Buka Google Colab, buat sel baru di bagian paling atas lalu klon repositori ini:
   ```bash
   !git clone https://github.com/Daburbf/Forest_Land_Fire.git Forest_Land_Fire_PCD
   %cd Forest_Land_Fire_PCD
   ```
   Atau langsung buka `notebooks/Forest_Land_Fire_PCD_2026.ipynb` dari tab **GitHub** di Google Colab.
2. Klik **Runtime → Run all**. Pustaka geospasial terpasang otomatis dan seluruh hasil (`results/`, `data/processed/`, `outputs/`) akan dihasilkan ulang secara otomatis.

### Opsi 2 — Google Colab via Google Drive
1. Upload folder `Forest_Land_Fire_PCD/` ke `MyDrive/Forest_Land_Fire_PCD/`.
2. Buka `notebooks/Forest_Land_Fire_PCD_2026.ipynb` dengan Google Colab.
3. Pada Bagian `00`, ubah `USE_GDRIVE = True` dan sesuaikan `GDRIVE_PROJECT_DIR` jika perlu.
4. Klik **Runtime → Run all**.

### Opsi 3 — Lingkungan Python Lokal
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Forest_Land_Fire_PCD_2026.ipynb
```

### Reprodusibilitas
- **Random Seed:** `SEED = 42`
- **Versi Pustaka Teruji:** Python `3.10.11`, `numpy==2.2.6`, `pandas==2.3.3`, `rasterio==1.4.4`, `geopandas==1.1.4`, `scikit-image==0.25.2`, `scikit-learn==1.7.2`, `scipy==1.15.3`, `opencv-python==5.0.0`, `matplotlib==3.10.9`.

---

## Atribusi Citra
- **Atribusi Wajib:** `Contains modified Copernicus Sentinel data 2026`
