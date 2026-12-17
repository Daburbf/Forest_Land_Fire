# Pemetaan & Analisis Bekas Kebakaran Ketapang (PCD Kelompok 10)

Notebook final tersedia di [PCD_Kelompok_10_FInal.ipynb](PCD_Kelompok_10_FInal.ipynb) — dapat dibuka langsung di [Google Colab](https://colab.research.google.com/github/Daburbf/Forest_Land_Fire/blob/main/PCD_Kelompok_10_FInal.ipynb) dan dijalankan berurutan dari atas ke bawah (*Run all*). Seluruh keluaran eksekusi terakhir sudah tersimpan di dalam notebook.

## Berkas Utama

| Berkas | Keterangan |
| --- | --- |
| [PCD_Kelompok_10_FInal.ipynb](PCD_Kelompok_10_FInal.ipynb) | Notebook final gabungan (70 sel, 22 bagian + kesimpulan) |
| [firms_ketapang_2026.csv](firms_ketapang_2026.csv) | Data titik api NASA FIRMS VIIRS NOAA-21 wilayah Ketapang (24 Jul – 2 Okt 2026, diunduh otomatis oleh notebook) |
| [Groundtruth-manual.txt](Groundtruth-manual.txt) | Daftar nomor titik sampel interpretasi visual manual pada komposit SWIR |

## Data & Wilayah Kajian

- **Citra satelit:** 28 GeoTIFF **Copernicus Sentinel-2 L2A** (4 tanggal tahun 2026: **24 Juli**, **18 Agustus**, **2 September**, dan **2 Oktober**; 6 kanal spektral `B02, B03, B04, B08, B11, B12` + `SCL`). Seluruh GeoTIFF diunduh otomatis oleh Sel 1 dari folder Google Drive kelompok (`RANDOM_SEED = 42`).
- **Wilayah kajian:** Kabupaten Ketapang, Kalimantan Barat (`EPSG:32749`, grid kerja `995 × 889` piksel beresolusi `20 × 20 m` atau `0,04 ha/piksel`, irisan valid bebas awan Juli–Oktober `87,98%` atau `31.130,00 ha`).
- **Acuan ground truth (2 sumber independen pada 160 titik di 16 blok spasial):**
  1. **NASA FIRMS VIIRS NOAA-21** (`4.570` deteksi valid `confidence n/h` periode 24 Jul – 2 Okt 2026; `3.896` deteksi di dalam AOI, `3.206` pada piksel bebas awan): menghasilkan `142` titik tegas (`102` terbakar `≤ 375 m`, `40` tidak terbakar `> 500 m`, `18` zona transisi diabaikan).
  2. **Visual Manual SWIR** (`160` titik: `119` terbakar, `41` tidak terbakar). Kesepakatan antara NASA FIRMS dan Visual Manual pada 142 titik irisan mencapai **79,58%**.

## Alur Pipeline

1. **Eksplorasi & Prapemrosesan:** Audit 28 GeoTIFF, statistik kanal 4 bulan, komposisi kelas SCL, reprojeksi ke grid UTM 20 m, masking awan/bayangan/kabut/air, dan filter Gaussian.
2. **Segmentasi & Morfologi:** Perhitungan NBR & dNBR (Juli–Oktober), ambang **Otsu *from scratch*** (`0,3605`, η* = `0,7691`) dan **USGS ≥ 0,27**, pembersihan morfologi (*opening–closing* + penyaringan bercak `< 25` piksel / `< 1 ha`), serta analisis tren bulanan.
3. **Ekstraksi Fitur & Representasi:** Fitur bentuk & spektral per bercak, tekstur **GLCM *from scratch***, serta kontur dan **kode rantai Freeman**.
4. **Klasifikasi & Evaluasi:** Pembuatan template 160 titik (16 blok spasial), pelabelan dengan **NASA FIRMS** dan **Visual Manual SWIR**, pelatihan **Random Forest** (*SelectKBest* 6 fitur + *Spatial Block CV 5-fold*), pemetaan akhir, serta validasi spasial seluruh 3.896 hotspot FIRMS.

## Ringkasan Hasil Evaluasi

| Metode | Luas (Ha) | Bercak | Acuan Ground Truth | IoU | Presisi | Recall | F1 | Akurasi |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Otsu + Morfologi | 12.106,56 | 154 | NASA FIRMS (`N=142`) | 0,5288 | 0,9649 | 0,5392 | 0,6918 | 0,6549 |
| USGS ≥0,27 + Morfologi | 13.907,44 | 140 | NASA FIRMS (`N=142`) | 0,5741 | 0,9118 | 0,6078 | 0,7294 | 0,6761 |
| Random Forest (OOF CV) | 15.588,84 | 187 | NASA FIRMS (`N=142`) | 0,6271 | 0,8222 | 0,7255 | 0,7708 | 0,6901 |
| Otsu + Morfologi | 12.106,56 | 154 | Visual Manual (`N=160`) | 0,5083 | 0,9839 | 0,5126 | 0,6740 | 0,6312 |
| USGS ≥0,27 + Morfologi | 13.907,44 | 140 | Visual Manual (`N=160`) | 0,5868 | 0,9726 | 0,5966 | 0,7396 | 0,6875 |
| Random Forest (OOF CV) | 15.588,84 | 187 | Visual Manual (`N=160`) | 0,7398 | 0,9579 | 0,7647 | 0,8505 | 0,8000 |

- **Validasi spasial hotspot (3.206 hotspot bebas awan dalam AOI):** tepat di dalam masker (`0 m`) sebesar **75,42%** (Otsu), **80,69%** (USGS), dan **86,12%** (Random Forest); dalam radius `≤ 500 m` sebesar **99,28%** (Otsu), **99,72%** (USGS), dan **99,97%** (Random Forest).
- **Catatan batasan:** Luas terbakar hanya dihitung pada area bebas awan (`690` dari `3.896` hotspot berada di bawah tutupan awan/masker).

---

Contains modified Copernicus Sentinel data 2026. Data hotspot berasal dari NASA FIRMS VIIRS NOAA-21.
