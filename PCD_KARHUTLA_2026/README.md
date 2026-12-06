# PCD_KARHUTLA_2026 — Analisis Spatiotemporal Area Terbakar Ketapang, Kalimantan Barat (Juli–Oktober 2026)

## Deskripsi Proyek
Pipeline Pengolahan Citra Digital (PCD) reprodusibel untuk pemetaan dan analisis spatiotemporal area terbakar karhutla di Kabupaten Ketapang, Kalimantan Barat menggunakan citra **Copernicus Sentinel-2 Level-2A** (20 m) dan data hotspot **NASA FIRMS VIIRS 375 m** (Juli–Oktober 2026).

## Struktur Direktori
- `data/raw/nasa_firms/` — CSV hotspot NASA FIRMS bulanan, provinsi, Kabupaten Ketapang, dan AOI terpilih.
- `data/raw/copernicus/` — Kanal mentah Sentinel-2 L2A (`.jp2`) dan metadata `MTD_MSIL2A.xml`.
- `data/processed/` — Raster reflektans permukaan 20 m terpotong AOI & bebas awan (GeoTIFF).
- `data/reference/` — Batas administrasi geoBoundaries & templat/sampel referensi interpretasi visual.
- `results/rasters/` — GeoTIFF NBR, dNBR, NDVI, NDMI, cloud mask, masker terbakar, severity, dan klasifikasi RF.
- `results/vectors/` — GeoJSON & GeoPackage AOI terpilih, klaster hotspot, dan poligon bercak terbakar.
- `results/tables/` — Seluruh tabel statistik CSV (hotspot, metadata scene, sensitivitas Otsu, fitur bercak, evaluasi model, ringkasan bulanan).
- `results/figures/` & `results/maps/` — Grafik dan peta kartografis resolusi 300 DPI.
- `documentation/` — Konfigurasi parameter, ringkasan metodologi, dan inventaris berkas.

## Urutan Eksekusi
Jalankan seluruh sel pada notebook `PCD_Karhutla_Ketapang_Kalbar_2026_Colab.ipynb` secara berurutan (Bagian 1 s.d. 28) di Google Colab setelah menyimpan kredensial `FIRMS_MAP_KEY`, `CDSE_USERNAME`, dan `CDSE_PASSWORD` pada Colab Secrets.

## Atribusi Resmi
- Contains modified Copernicus Sentinel data 2026.
- NASA Fire Information for Resource Management System (FIRMS) VIIRS 375 m Active Fire Data.
- Batas administrasi: geoBoundaries (`gbOpen/IDN/ADM1` & `ADM2`).
