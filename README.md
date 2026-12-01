# Pemetaan Area Terbakar Karhutla Ketapang 2026 (Sentinel-2 L2A)

Repositori tugas besar Pengolahan Citra Digital (Program Studi Informatika, Institut Teknologi Kalimantan, Semester Gasal 2026/2027).

Proyek ini membangun pipeline pengolahan citra satelit Sentinel-2 Level-2A untuk menjawab pertanyaan:

> Berapa hektare area terbakar yang teridentifikasi di Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat antara Juli dan Oktober 2026, serta berapa jumlah bercak terbakar terpisah yang terbentuk?

## Data dan Wilayah Studi

- **AOI:** Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat (`110,22°–110,38° BT`, `2,05°–1,89° LS`; `17,80 × 17,69 km`; `31.493,11 ha`). Batas poligon tersedia di `aoi/study_area.geojson`.
- **Citra Utama:** Pasangan Sentinel-2 L2A tile `T49MDT` (`EPSG:32749`), dipotong sesuai AOI dan diselaraskan ke grid `20 m` (`886 × 891` piksel, `0,04 ha/piksel`).
  - Pra-kebakaran: `2026-07-09` (Sentinel-2B, awan AOI `0,00%`)
  - Pasca-kebakaran: `2026-10-02` (Sentinel-2C, awan AOI `0,82%`)
  - Detail lengkap ID produk, waktu UTC, dan kanal ada di `metadata/scene_inventory.csv` dan `DATA_SOURCES.md`.
- **Data Referensi:** `data/reference/reference_samples.csv` berisi 158 titik hasil interpretasi visual (75 terbakar, 83 tidak terbakar) yang dibagi ke 16 blok spasial 4×4 (`B00`–`B33`).

## Ringkasan Hasil

Seluruh kanal dikalibrasi ke reflektans permukaan (`DN / 10000`), dibersihkan dari awan dan air menggunakan `SCL`, lalu dinormalisasi antarwaktu dengan 37.779 piksel pseudo-invarian (`dNBR_offset = 0,0874`). Setelah segmentasi, masker dibersihkan dengan morfologi *opening–closing* 3×3 dan disaring untuk bercak minimal 1,0 ha (25 piksel).

| Metode | Luas Terbakar (ha) | % AOI | Jumlah Bercak (>= 1 ha) | F1 (158 sampel) | IoU (158 sampel) | F1 (44 uji spasial) | IoU (44 uji spasial) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ambang Otsu Global (`dNBR_norm > 0,2195`) | 10.647,56 | 33,81% | 114 | 0,7971 | 0,6627 | 0,7429 | 0,5909 |
| Ambang Adaptif Lokal (`sigma=25, C=0,05`) | 5.340,80 | 16,96% | 242 | 0,7903 | 0,6533 | 0,7097 | 0,5500 |
| Random Forest (14 fitur, 300 pohon) | 5.850,28 | 18,58% | 203 | — | — | 0,9744 | 0,9500 |

Dua algoritma inti ditulis dari definisinya dan diverifikasi terhadap `scikit-image`:
- `otsu_threshold_scratch` di `src/segmentation.py` — ambang identik (`0,2195` vs `0,2195`, selisih `0,000000`).
- `glcm_scratch` dan `glcm_props_scratch` di `src/feature_extraction.py` — 5 fitur Haralick (`contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation`), selisih maksimum `5,55e-13`.

## Struktur Folder

```text
Forest_Land_Fire_PCD/
├── aoi/
│   └── study_area.geojson
├── data/
│   ├── raw/                  # 14 file GeoTIFF Sentinel-2 L2A (pre & post, ~41 MB)
│   └── reference/            # 158 titik sampel referensi (CSV & GeoJSON)
├── metadata/
│   └── scene_inventory.csv
├── src/
│   ├── acquisition.py        # Akuisisi citra & inventaris scene
│   ├── exploration.py        # Statistik kanal, histogram, SCL
│   ├── preprocessing.py      # Resampling 20 m, kalibrasi BOA, masking SCL, PIF
│   ├── segmentation.py       # NBR/dNBR, Otsu mandiri, adaptif lokal, morfologi, CCL
│   ├── feature_extraction.py # Fitur bentuk, spektral, dan GLCM mandiri
│   ├── representation.py     # Kontur, kode rantai Freeman, peta hasil
│   └── evaluation.py         # Metrik evaluasi, error analysis, Random Forest
├── notebooks/
│   └── Forest_Land_Fire_PCD_2026.ipynb
├── Documents/                # Proposal dan Laporan Teknis (.docx & .pdf)
├── DATA_SOURCES.md
├── requirements.txt
└── README.md
```

## Cara Menjalankan

### Google Colab (Google Drive — Disarankan untuk Tim & Penilai)
- Folder Google Drive bersama: https://drive.google.com/drive/folders/1MJCLVGEbBjA_plWJHp3Ru7YLqmhJzv2L?usp=drive_link
- Buka `notebooks/Forest_Land_Fire_PCD_2026.ipynb` di Google Colab lalu jalankan **Runtime -> Run all**.
- Jika folder sudah ada di `MyDrive/Forest_Land_Fire_PCD` (atau sudah ditambahkan via *Add shortcut to Drive*), notebook otomatis membacanya dari Google Drive; jika belum, notebook otomatis mengunduh folder Drive bersama tersebut via `gdown`.

### Google Colab (GitHub)
1. Clone repositori ini di sel pertama Colab:
   ```bash
   !git clone https://github.com/Daburbf/Forest_Land_Fire.git Forest_Land_Fire_PCD
   %cd Forest_Land_Fire_PCD
   ```
2. Buka `notebooks/Forest_Land_Fire_PCD_2026.ipynb` lalu jalankan **Runtime -> Run all**.

### Lokal
```bash
pip install -r requirements.txt
jupyter notebook notebooks/Forest_Land_Fire_PCD_2026.ipynb
```

### Lingkungan & Reprodusibilitas
- Random seed: `SEED = 42`
- Versi pustaka yang diuji: Python `3.10.11`, `numpy==2.2.6`, `pandas==2.3.3`, `rasterio==1.4.4`, `geopandas==1.1.4`, `scikit-image==0.25.2`, `scikit-learn==1.7.2`, `scipy==1.15.3`, `opencv-python==5.0.0`, `matplotlib==3.10.9`.

## Tim Penyusun

- Daniel Juan Haris Hutajulu (11241024)
- Bhisma Aprian Prayogi (11241018)
- Nabil Arif Ikhwanul Hakim (11241066)

Dosen Pengampu: Rizky Amelia, S.Si., M.Han.

## Atribusi

Contains modified Copernicus Sentinel data 2026.
