# Data Sources and Scene Documentation

## 1. Study Area (AOI)
- **Subdistrict:** Kecamatan Matan Hilir Selatan, Kabupaten Ketapang, Kalimantan Barat, Indonesia
- **WGS84 Bounding Box:** `[110.22, -2.05, 110.38, -1.89]` (17.80 km x 17.69 km; 31,493.1 ha)
- **Boundary File:** `aoi/study_area.geojson`

## 2. Satellite Imagery
- **Collection:** Copernicus Sentinel-2 Level-2A (Surface Reflectance, Processing Baseline 05.12 / 05.13)
- **Primary Catalog:** Copernicus Data Space Ecosystem (CDSE) — https://browser.dataspace.copernicus.eu/
- **COGs Downloaded From:** Earth Search AWS STAC (`sentinel-2-l2a`) matching exact Copernicus `.SAFE` products verified against CDSE OData API.
- **Required Attribution:** `Contains modified Copernicus Sentinel data 2026`

| Role | Mission | Product ID | Acquisition UTC | Scene Cloud (%) | AOI Cloud (%) | CRS | Original Size (MB) | Downloaded AOI Size (MB) |
|---|---|---|---|---|---|---|---|---|
| Pre-fire | Sentinel-2B | `S2B_MSIL2A_20260709T024529_N0512_R132_T49MDT_20260709T062503.SAFE` | `2026-07-09 02:45:29` | 1.50 | 0.00 | EPSG:32749 | 1131.93 | 20.79 |
| Post-fire | Sentinel-2C | `S2C_MSIL2A_20261002T024531_N0513_R132_T49MDT_20261002T060809.SAFE` | `2026-10-02 02:45:31` | 35.72 | 0.82 | EPSG:32749 | 1114.31 | 20.16 |

## 3. Radiometric Calibration & Grid Alignment
- **Radiometric Scale/Offset:** Sentinel-2 L2A PB >= 04.00 applies a `+1000` DN offset (`reflectance = (DN - 1000) / 10000`, clipped to `[0, 1]`).
- **Analysis Grid:** All spectral bands are harmonized to the native 20 m SWIR grid (`886 x 891` pixels, `0.04 ha/pixel`) using average resampling for 10 m bands (`B02, B03, B04, B08`) and nearest-neighbor resampling for categorical `SCL`.

## 4. Reference Dataset & Incident Sources
- **Reference Samples:** `data/reference/reference_samples.csv` and `reference_samples.geojson` (158 visually interpreted points across 16 spatial blocks: 75 Burned, 83 Unburned).
- **Hotspot & Incident Background:**
  - Databoks (2026) *SiPongi KLHK: 24.466 Titik Panas Terdeteksi dalam 24 Jam pada 30 Agustus 2026*.
  - NU Online / WALHI (2026) *34.262 Titik Panas di Kalimantan Januari–Juli 2026, 17.236 di Kalimantan Barat*.
  - Pemerintah Kabupaten Ketapang & Media Lokal (2026) *Laporan Status Tanggap Darurat Karhutla Kabupaten Ketapang (Kec. Matan Hilir Selatan & Kendawangan)*.
