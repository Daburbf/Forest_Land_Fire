# Pemetaan bekas kebakaran di Ketapang

Buka [PCD_Kelompok_10.ipynb](PCD_Kelompok_10.ipynb) di Jupyter atau Google Colab dan jalankan sel dari atas ke bawah. Hasil eksekusi terakhir tersedia langsung di notebook.

## Data

Notebook mengunduh 38 GeoTIFF dan 2 CSV dari [folder Google Drive kelompok](https://drive.google.com/drive/folders/1qcFcycWgokuNPWSBslz2rQyKissSx6bb) saat berkas belum tersedia. Salinan lokal disimpan di `PCD_KARHUTLA_2026/data/processed/Kelompok10/` dan diabaikan Git.

| Wilayah | Tanggal citra 2026 | Kegunaan |
| --- | --- | --- |
| Citra bulanan | 24 Juli, 18 Agustus, 2 September, 2 Oktober | Pemetaan perubahan NBR dan perbandingan Otsu, ambang adaptif, dan Random Forest |
| Citra berlabel | 9 Juli dan 2 Oktober | Pelatihan dan uji spasial dengan titik interpretasi, serta pencocokan dengan NASA FIRMS |

Kedua wilayah memiliki batas berbeda. Skor uji berlaku pada titik di wilayah berlabel. Area tanpa pasangan piksel valid dikeluarkan dari perhitungan luas.

Contains modified Copernicus Sentinel data 2026. Data hotspot berasal dari NASA FIRMS VIIRS NOAA-21.
