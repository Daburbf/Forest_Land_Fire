# Sumber Data dan Dokumentasi Citra Satelit (`DATA_SOURCES.md`)

## 1. Area of Interest (AOI)
- **Lokasi:** Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat, Indonesia
- **Bounding Box (WGS84 / EPSG:4326):** `[110.22, -2.05, 110.38, -1.89]`
- **Bounding Box (UTM Zone 49S / EPSG:32749):** `(413240.0, 9773380.0, 431060.0, 9791100.0)`
- **Dimensi & Luas:** `17,80 km × 17,69 km` (`31.493,11 ha`)
- **Berkas Geometri:** `aoi/study_area.geojson`

## 2. Pasangan Citra Sentinel-2 Level-2A
Seluruh citra diambil dari arsip terbuka **Copernicus Sentinel-2 L2A** melalui **AWS Earth Search Cloud-Optimized GeoTIFF (COG)** yang sepadan dengan produk resmi Copernicus Data Space Ecosystem (CDSE).

| Peran | Misi | Product ID (`.SAFE`) | Tanggal Akuisisi (UTC) | Baseline | Awan Scene | Awan AOI | Ukuran Potongan AOI |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Pre-fire** | Sentinel-2B | `S2B_MSIL2A_20260709T024529_N0512_R132_T49MDT_20260709T062503.SAFE` | `2026-07-09 02:45:29` | `05.12` | `1,45%` | `0,00%` | `20,48 MB` |
| **Post-fire** | Sentinel-2C | `S2C_MSIL2A_20261002T024531_N0513_R132_T49MDT_20261002T060809.SAFE` | `2026-10-02 02:45:31` | `05.13` | `35,68%` | `0,82%` | `20,47 MB` |

- **Referensi Katalog STAC:**
  - Pre-fire: `https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_49MDT_20260709_0_L2A`
  - Post-fire: `https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_49MDT_20261002_0_L2A`
- **Kanal yang Digunakan (7 kanal per tanggal, total 14 GeoTIFF):**
  - Resolusi `10 m`: `B02` (Blue), `B03` (Green), `B04` (Red), `B08` (NIR)
  - Resolusi `20 m`: `B11` (SWIR1), `B12` (SWIR2), `SCL` (Scene Classification Layer)
- **Sistem Proyeksi:** `EPSG:32749` (WGS 84 / UTM zone 49S), grid analisis seragam `20 m` (`0,04 ha/piksel`).

## 3. Catatan Kalibrasi Radiometrik
- Arsip COG Earth Search menerapkan flag `earthsearch:boa_offset_applied = True` (offset `+1000` Processing Baseline >= 04.00 sudah dikurangkan saat pembuatan COG).
- Konversi reflektans permukaan (*Bottom-of-Atmosphere*) dilakukan dengan $\rho = \text{clip}(\text{DN} / 10000,\ 0,\ 1)$.

## 4. Data Referensi Validasi
- **Berkas:** `data/reference/reference_samples.csv`
- **Isi:** `158` titik sampel referensi berlabel (*burned* / *unburned*) terdistribusi dalam blok spasial `4×4` untuk evaluasi kuantitatif Tahap 7 & validasi silang blok spasial Tahap 8.

## 5. Atribusi & Lisensi Data
- **Atribusi Wajib:** `Contains modified Copernicus Sentinel data 2026`
- Data Sentinel-2 tersedia bebas dan terbuka berdasarkan *Copernicus Sentinel Data Legal Notice*.
