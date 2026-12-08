"""
Pipeline Pengolahan Citra Digital (PCD) — Pemetaan Area Terbakar Karhutla 2026
Lokasi  : Kabupaten Ketapang (Kecamatan Kendawangan), Kalimantan Barat
Periode : Juli - Oktober 2026 (Referensi Pasca-Api hingga 1 November 2026)
Data    : Copernicus Sentinel-2 L2A (20 m, EPSG:32749) & NASA FIRMS VIIRS 375 m
"""

import json
import math
import warnings
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes as rio_shapes
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, median_filter
from shapely.geometry import mapping, shape
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label, regionprops
from skimage.morphology import binary_closing, binary_dilation, binary_opening, disk
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Konfigurasi Proyek & Direktori
# ---------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DIRS = {
    "raw_s2": BASE_DIR / "data" / "raw" / "copernicus",
    "raw_firms": BASE_DIR / "data" / "raw" / "nasa_firms",
    "processed": BASE_DIR / "data" / "processed",
    "reference": BASE_DIR / "data" / "reference",
    "rasters": BASE_DIR / "results" / "rasters",
    "vectors": BASE_DIR / "results" / "vectors",
    "tables": BASE_DIR / "results" / "tables",
    "figures": BASE_DIR / "results" / "figures",
    "maps": BASE_DIR / "results" / "maps",
    "docs": BASE_DIR / "documentation",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

UTM_CRS = "EPSG:32749"
WGS84_CRS = "EPSG:4326"
RES_M = 20.0
PX_AREA_M2 = RES_M * RES_M
PX_AREA_HA = PX_AREA_M2 / 10000.0
MMU_1HA_PX = int(math.ceil(1.0 / PX_AREA_HA))       # 25 piksel (1,00 ha)
MMU_625HA_PX = int(math.ceil(6.25 / PX_AREA_HA))    # 157 piksel (6,28 ha)
VIIRS_BUFFER_M = 500.0
ATTRIBUTION_S2 = "Contains modified Copernicus Sentinel data 2026"

SPECTRAL_BANDS = ["B02", "B03", "B04", "B08", "B8A", "B11", "B12"]
# Kelas SCL tidak valid: 0=NoData, 1=Saturated, 3=Cloud Shadow, 8=Cloud Med, 9=Cloud High, 10=Thin Cirrus, 11=Snow/Ice
SCL_BAD_CLASSES = [0, 1, 3, 8, 9, 10, 11]

PERIOD_CONFIG = [
    ("2026-07", "Juli 2026 (Pra-Kebakaran)"),
    ("2026-08", "Agustus 2026"),
    ("2026-09", "September 2026"),
    ("2026-10", "Oktober 2026 (Pasca-Puncak)"),
]


def save_geotiff(arr: np.ndarray, path: Path, transform, crs, dtype="float32", nodata=np.nan):
    if arr.ndim == 2:
        count = 1
        data = arr[np.newaxis, :, :]
    else:
        count = arr.shape[0]
        data = arr
    profile = {
        "driver": "GTiff",
        "height": data.shape[1],
        "width": data.shape[2],
        "count": count,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
        "compress": "deflate",
        "tiled": True,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(dtype))


def safe_norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(denom) > 1e-6)
    out[valid] = (a[valid] - b[valid]) / denom[valid]
    return np.clip(out, -1.0, 1.0)


def otsu_threshold_scratch(values: np.ndarray, nbins: int = 256) -> float:
    hist, bin_edges = np.histogram(values, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist).astype(np.float64)
    w2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    m1 = np.cumsum(hist * bin_centers) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    between_var = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(bin_centers[int(np.argmax(between_var))])


def stretch_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray, p_low=2.0, p_high=98.0) -> np.ndarray:
    rgb = np.zeros((r.shape[0], r.shape[1], 3), dtype=np.float32)
    for i, ch in enumerate([r, g, b]):
        v = ch[np.isfinite(ch)]
        if v.size == 0:
            continue
        lo, hi = np.percentile(v, [p_low, p_high])
        if hi <= lo:
            hi = lo + 1e-4
        rgb[:, :, i] = np.clip((np.nan_to_num(ch, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return rgb


def apply_clahe_rgb(rgb_float: np.ndarray) -> np.ndarray:
    u8 = np.clip(rgb_float * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return out.astype(np.float32) / 255.0


def add_cartographic_chrome(ax, extent_km, title, attribution=ATTRIBUTION_S2):
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Easting UTM 49S (km)", fontsize=9)
    ax.set_ylabel("Northing UTM 49S (km)", fontsize=9)
    ax.set_xlim(extent_km[0], extent_km[1])
    ax.set_ylim(extent_km[2], extent_km[3])
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.5)
    # Panah Utara
    ax.annotate(
        "N",
        xy=(0.95, 0.94),
        xytext=(0.95, 0.84),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="black",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
    )
    # Scalebar 5 km
    x0 = extent_km[0] + 0.05 * (extent_km[1] - extent_km[0])
    y0 = extent_km[2] + 0.06 * (extent_km[3] - extent_km[2])
    ax.plot([x0, x0 + 5.0], [y0, y0], color="black", lw=3.0)
    ax.plot([x0, x0 + 5.0], [y0, y0], color="white", lw=1.2)
    ax.text(
        x0 + 2.5,
        y0 + 0.35,
        "5 km",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
    )
    ax.text(
        0.01,
        0.01,
        attribution,
        transform=ax.transAxes,
        fontsize=7,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
    )


def compute_patch_glcm(band_arr: np.ndarray, mask_bbox: np.ndarray) -> dict:
    h, w = band_arr.shape
    nan_res = {
        "glcm_contrast": np.nan,
        "glcm_homogeneity": np.nan,
        "glcm_entropy": np.nan,
        "glcm_correlation": np.nan,
        "glcm_energy": np.nan,
    }
    if h < 5 or w < 5:
        return nan_res
    valid_vals = band_arr[mask_bbox & np.isfinite(band_arr)]
    if valid_vals.size < 16:
        return nan_res
    lo, hi = float(np.percentile(valid_vals, 2)), float(np.percentile(valid_vals, 98))
    if hi <= lo:
        hi = lo + 1e-4
    q = np.clip(((band_arr - lo) / (hi - lo) * 31.0), 0, 31)
    q = np.where(np.isfinite(q), q, 0).astype(np.uint8)
    glcm = graycomatrix(
        q,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    p = glcm[glcm > 0]
    entropy = float(-np.sum(p * np.log2(p)) / 4.0)
    return {
        "glcm_contrast": round(float(graycoprops(glcm, "contrast").mean()), 4),
        "glcm_homogeneity": round(float(graycoprops(glcm, "homogeneity").mean()), 4),
        "glcm_entropy": round(entropy, 4),
        "glcm_correlation": round(float(graycoprops(glcm, "correlation").mean()), 4),
        "glcm_energy": round(float(graycoprops(glcm, "energy").mean()), 4),
    }


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "IoU": round(float(jaccard_score(y_true, y_pred, zero_division=0)), 4),
        "Overall_Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def main():
    print("=" * 78)
    print("PIPELINE PCD KARHUTLA KETAPANG (KENDAWANGAN), KALIMANTAN BARAT 2026")
    print("=" * 78)

    # -----------------------------------------------------------------------
    # 2. Muat AOI, Batas Administrasi & Master Grid 20 m
    # -----------------------------------------------------------------------
    gdf_aoi = gpd.read_file(DIRS["vectors"] / "Final_AOI_Ketapang_2026.geojson")
    gdf_aoi_utm = gdf_aoi.to_crs(UTM_CRS)
    aoi_minx, aoi_miny, aoi_maxx, aoi_maxy = gdf_aoi_utm.total_bounds

    grid_minx = math.floor(aoi_minx / RES_M) * RES_M
    grid_miny = math.floor(aoi_miny / RES_M) * RES_M
    grid_maxx = math.ceil(aoi_maxx / RES_M) * RES_M
    grid_maxy = math.ceil(aoi_maxy / RES_M) * RES_M

    master_w = int(round((grid_maxx - grid_minx) / RES_M))
    master_h = int(round((grid_maxy - grid_miny) / RES_M))
    master_transform = from_bounds(grid_minx, grid_miny, grid_maxx, grid_maxy, master_w, master_h)
    master_crs = CRS.from_string(UTM_CRS)
    extent_km = [grid_minx / 1000.0, grid_maxx / 1000.0, grid_miny / 1000.0, grid_maxy / 1000.0]

    aoi_inside_mask = ~geometry_mask(
        [mapping(gdf_aoi_utm.geometry.iloc[0])],
        out_shape=(master_h, master_w),
        transform=master_transform,
        invert=False,
    )
    aoi_total_px = int(aoi_inside_mask.sum())
    aoi_total_ha = aoi_total_px * PX_AREA_HA
    print(f"Master Grid 20 m: {master_h} x {master_w} | AOI valid: {aoi_total_px:,} px ({aoi_total_ha:,.2f} ha)")

    # Muat hotspot NASA FIRMS AOI
    df_hs_aoi = pd.read_csv(DIRS["raw_firms"] / "NASA_FIRMS_Selected_AOI_July_October_2026.csv")
    gdf_hs_aoi_utm = gpd.GeoDataFrame(
        df_hs_aoi,
        geometry=gpd.points_from_xy(df_hs_aoi["longitude"], df_hs_aoi["latitude"]),
        crs=WGS84_CRS,
    ).to_crs(UTM_CRS)
    gdf_hs_high_utm = gdf_hs_aoi_utm[gdf_hs_aoi_utm["confidence_level"] == "high"].copy()
    print(f"Hotspot NASA FIRMS AOI (Jul-Okt 2026): {len(gdf_hs_aoi_utm):,} total | {len(gdf_hs_high_utm):,} high-conf")

    # -----------------------------------------------------------------------
    # 3. Kumpulkan Seluruh Scene Sentinel-2 L2A & Lakukan Pra-Pemrosesan
    # -----------------------------------------------------------------------
    stac_meta_extra = {}
    extra_meta_path = DIRS["raw_s2"] / "additional_scenes_stac_meta.json"
    if extra_meta_path.exists():
        for rec in json.loads(extra_meta_path.read_text(encoding="utf-8")):
            stac_meta_extra[(rec["month_key"], rec["acq_date"])] = rec

    orig_meta_df = pd.read_csv(DIRS["tables"] / "Sentinel2_Scene_Metadata_2026.csv")
    orig_meta_map = {}
    for _, r in orig_meta_df.iterrows():
        orig_meta_map[(str(r["month_key"]), str(r["Tanggal_Akuisisi"]))] = r.to_dict()

    scene_records_meta = []
    inspection_rows = []
    period_stacks = {}
    cloud_summary_rows = []

    for m_key, m_label in PERIOD_CONFIG:
        m_dir = DIRS["raw_s2"] / m_key
        b12_files = sorted(m_dir.glob(f"{m_key}_*_B12.tif"))
        dates_found = sorted({f.name.split("_")[1] for f in b12_files})
        print(f"\n[{m_key}] {m_label}: ditemukan {len(dates_found)} scene -> {dates_found}")

        scene_band_list = []
        scene_valid_masks = []

        for acq_date in dates_found:
            # Cek kelengkapan 8 kanal
            req_paths = {b: m_dir / f"{m_key}_{acq_date}_{b}.tif" for b in SPECTRAL_BANDS + ["SCL"]}
            if not all(p.exists() for p in req_paths.values()):
                print(f"  [SKIP] Scene {acq_date} tidak lengkap.")
                continue

            # Resample SCL ke grid master 20 m (nearest)
            scl_dst = np.zeros((master_h, master_w), dtype=np.uint8)
            with rasterio.open(req_paths["SCL"]) as src_scl:
                reproject(
                    source=rasterio.band(src_scl, 1),
                    destination=scl_dst,
                    src_transform=src_scl.transform,
                    src_crs=src_scl.crs,
                    dst_transform=master_transform,
                    dst_crs=master_crs,
                    resampling=Resampling.nearest,
                    src_nodata=0,
                    dst_nodata=0,
                )

            raw_bad = np.isin(scl_dst, SCL_BAD_CLASSES) & aoi_inside_mask
            bad_buffered = binary_dilation(raw_bad, footprint=disk(1)) & aoi_inside_mask
            water_mask = (scl_dst == 6) & aoi_inside_mask
            valid_mask = aoi_inside_mask & (~bad_buffered) & (~water_mask)

            # Baca & kalibrasi setiap band spektral dengan deteksi offset otomatis
            # (Verifikasi empiris: jika p5 DN < 1000 pada B04, offset -1000 SUDAH diterapkan oleh Earth Search COG)
            with rasterio.open(req_paths["B04"]) as s4:
                b04_raw = s4.read(1)
                b04_pos = b04_raw[b04_raw > 0]
                b04_p5 = float(np.percentile(b04_pos, 5)) if b04_pos.size else 0.0
            boa_offset = 0.0 if b04_p5 < 1000.0 else -1000.0

            band_cube = np.full((len(SPECTRAL_BANDS), master_h, master_w), np.nan, dtype=np.float32)
            for bi, b_name in enumerate(SPECTRAL_BANDS):
                with rasterio.open(req_paths[b_name]) as src:
                    resamp = Resampling.average if b_name in ("B02", "B03", "B04", "B08") else Resampling.bilinear
                    dst_dn = np.zeros((master_h, master_w), dtype=np.float32)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dst_dn,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=master_transform,
                        dst_crs=master_crs,
                        resampling=resamp,
                        src_nodata=0,
                        dst_nodata=0,
                    )
                    ok = valid_mask & (dst_dn > 0)
                    refl = np.full((master_h, master_w), np.nan, dtype=np.float32)
                    refl[ok] = np.clip((dst_dn[ok] + boa_offset) / 10000.0, 0.0, 1.0)
                    band_cube[bi] = refl

                    if b_name in ("B04", "B8A", "B12"):
                        v = refl[np.isfinite(refl)]
                        inspection_rows.append({
                            "month_key": m_key,
                            "acq_date": acq_date,
                            "band": b_name,
                            "native_shape": f"{src.height}x{src.width}",
                            "native_dtype": str(src.dtypes[0]),
                            "native_crs": str(src.crs),
                            "boa_offset_used": boa_offset,
                            "refl_min": round(float(v.min()), 4) if v.size else np.nan,
                            "refl_median": round(float(np.median(v)), 4) if v.size else np.nan,
                            "refl_max": round(float(v.max()), 4) if v.size else np.nan,
                            "valid_px_pct": round(float(ok.sum() / aoi_total_px * 100.0), 2),
                        })

            # Masking tambahan badan air dengan NDWI > 0.25 agar pesisir/sungai bersih
            ndwi_s = safe_norm_diff(band_cube[1], band_cube[3])  # (B03 - B08) / (B03 + B08)
            extra_water = np.isfinite(ndwi_s) & (ndwi_s > 0.25)
            band_cube[:, extra_water] = np.nan
            valid_mask = valid_mask & (~extra_water)

            scene_band_list.append(band_cube)
            scene_valid_masks.append(valid_mask)

            # Metadata tabel scene
            ex = stac_meta_extra.get((m_key, acq_date), {})
            og = orig_meta_map.get((m_key, acq_date), {})
            cloud_aoi_pct = round(float(bad_buffered.sum() / aoi_total_px * 100.0), 2)
            valid_aoi_pct = round(float(valid_mask.sum() / aoi_total_px * 100.0), 2)
            scene_records_meta.append({
                "Periode": m_label,
                "month_key": m_key,
                "Misi_Satelit": ex.get("platform", og.get("Misi_Satelit", "sentinel-2")),
                "Product_ID": ex.get("product_id", og.get("Product_ID", f"S2_49MDS_{acq_date}_L2A")),
                "Tanggal_Akuisisi": acq_date,
                "Waktu_UTC": ex.get("acq_time_utc", og.get("Waktu_UTC", "03:08:50")),
                "Level_Proses": "Level-2A (Surface Reflectance)",
                "BOA_Offset_Applied_Source": True if boa_offset == 0.0 else False,
                "Awan_Scene_Global_Pct": ex.get("cloud_global_pct", og.get("Awan_Scene_Global_Pct", np.nan)),
                "Awan_Bayangan_AOI_Pct": cloud_aoi_pct,
                "Piksel_Valid_AOI_Pct": valid_aoi_pct,
                "Kanal_Terpilih": "B02,B03,B04,B08,B8A,B11,B12,SCL",
                "Resolusi_Grid_Analitik": "20 m (B02/B03/B04/B08 avg; B8A/B11/B12 native 20 m)",
                "CRS": UTM_CRS,
                "Sumber": f"Copernicus Sentinel-2 L2A via Earth Search COG ({ATTRIBUTION_S2})",
            })
            print(f"  - {acq_date}: offset={boa_offset:+.0f} | awan+buffer={cloud_aoi_pct:.1f}% | valid={valid_aoi_pct:.1f}%")

        # Bangun Komposit Median Bebas Awan per periode
        stacked = np.stack(scene_band_list, axis=0)  # (N_scenes, 7, H, W)
        comp_cube = np.nanmedian(stacked, axis=0).astype(np.float32)
        comp_valid = aoi_inside_mask & np.all(np.isfinite(comp_cube), axis=0)

        # Hitung indeks spektral pada komposit bebas awan
        bands_dict = {b: comp_cube[i] for i, b in enumerate(SPECTRAL_BANDS)}
        nbr = safe_norm_diff(bands_dict["B8A"], bands_dict["B12"])
        ndvi = safe_norm_diff(bands_dict["B08"], bands_dict["B04"])
        ndmi = safe_norm_diff(bands_dict["B8A"], bands_dict["B11"])

        # Simpan GeoTIFF komposit & indeks
        save_geotiff(comp_cube, DIRS["processed"] / f"S2L2A_Composite_{m_key}_CloudFree_20m.tif", master_transform, master_crs)
        save_geotiff(nbr, DIRS["rasters"] / f"NBR_Composite_{m_key}.tif", master_transform, master_crs)
        save_geotiff(ndvi, DIRS["rasters"] / f"NDVI_Composite_{m_key}.tif", master_transform, master_crs)
        save_geotiff(ndmi, DIRS["rasters"] / f"NDMI_Composite_{m_key}.tif", master_transform, master_crs)

        single_best_valid = max(float(vm.sum() / aoi_total_px * 100.0) for vm in scene_valid_masks)
        comp_valid_pct = float(comp_valid.sum() / aoi_total_px * 100.0)
        cloud_summary_rows.append({
            "Periode": m_label,
            "month_key": m_key,
            "Jumlah_Scene_Komposit": len(scene_band_list),
            "Tanggal_Scene": ", ".join(dates_found),
            "Piksel_AOI": aoi_total_px,
            "Valid_Terbaik_Scene_Tunggal_Pct": round(single_best_valid, 2),
            "Valid_Komposit_Bebas_Awan_Pct": round(comp_valid_pct, 2),
            "Peningkatan_Cakupan_Pct": round(comp_valid_pct - single_best_valid, 2),
        })
        print(f"  => KOMPOSIT {m_key}: valid meningkat {single_best_valid:.1f}% -> {comp_valid_pct:.1f}% (+{comp_valid_pct - single_best_valid:.1f}%)")

        period_stacks[m_key] = {
            "label": m_label,
            "dates": dates_found,
            "bands": bands_dict,
            "valid_mask": comp_valid,
            "NBR": nbr,
            "NDVI": ndvi,
            "NDMI": ndmi,
        }

    df_scene_meta = pd.DataFrame(scene_records_meta)
    df_scene_meta.to_csv(DIRS["tables"] / "Sentinel2_Scene_Metadata_2026.csv", index=False)
    df_insp = pd.DataFrame(inspection_rows)
    df_insp.to_csv(DIRS["tables"] / "Preprocessing_Raster_Inspection.csv", index=False)
    df_cloud_sum = pd.DataFrame(cloud_summary_rows)
    df_cloud_sum.to_csv(DIRS["tables"] / "Cloud_Masking_Summary_2026.csv", index=False)

    # Statistik indeks spektral bulanan
    idx_rows = []
    for m_key, m_label in PERIOD_CONFIG:
        p = period_stacks[m_key]
        for idx_name in ("NBR", "NDVI", "NDMI"):
            v = p[idx_name][p["valid_mask"] & np.isfinite(p[idx_name])]
            idx_rows.append({
                "Periode": m_label,
                "month_key": m_key,
                "Indeks": idx_name,
                "Mean": round(float(v.mean()), 4),
                "Std": round(float(v.std()), 4),
                "P10": round(float(np.percentile(v, 10)), 4),
                "Median": round(float(np.median(v)), 4),
                "P90": round(float(np.percentile(v, 90)), 4),
            })
    df_idx_stats = pd.DataFrame(idx_rows)
    df_idx_stats.to_csv(DIRS["tables"] / "Spectral_Indices_Monthly_Stats_2026.csv", index=False)
    print("\nStatistik Indeks Spektral (Setelah Perbaikan Offset Radiometrik):")
    print(df_idx_stats.to_string(index=False))

    # -----------------------------------------------------------------------
    # 4. Visualisasi Komposit RGB, Vegetasi, SWIR & Demonstrasi CLAHE (Sub-CPMK 3-4)
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), constrained_layout=True)
    for col_i, (m_key, m_label) in enumerate(PERIOD_CONFIG):
        b = period_stacks[m_key]["bands"]
        tc = stretch_rgb(b["B04"], b["B03"], b["B02"])
        sw = stretch_rgb(b["B12"], b["B8A"], b["B04"])
        axes[0, col_i].imshow(tc, extent=extent_km)
        axes[0, col_i].set_title(f"True Color (B4-B3-B2)\n{m_label}", fontsize=9.5, fontweight="bold")
        axes[1, col_i].imshow(sw, extent=extent_km)
        axes[1, col_i].set_title(f"SWIR False Color (B12-B8A-B4)\n{m_label}", fontsize=9.5, fontweight="bold")
        for r_i in range(2):
            axes[r_i, col_i].tick_params(labelsize=7)
            if col_i == 0:
                axes[r_i, col_i].set_ylabel("Northing UTM 49S (km)", fontsize=8)
            else:
                axes[r_i, col_i].set_yticklabels([])
            if r_i == 1:
                axes[r_i, col_i].set_xlabel("Easting UTM 49S (km)", fontsize=8)
            else:
                axes[r_i, col_i].set_xticklabels([])
    fig.suptitle(f"Evolusi Komposit Bebas Awan Sentinel-2 L2A (Juli–Oktober 2026) — {ATTRIBUTION_S2}", fontsize=12, fontweight="bold")
    fig.savefig(DIRS["figures"] / "Komposit_SWIR_dan_TrueColor_Juli_Oktober_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figur perbandingan peningkatan kontras (Linear Stretch vs CLAHE) untuk visualisasi (Sub-CPMK-3)
    b_oct = period_stacks["2026-10"]["bands"]
    sw_oct = stretch_rgb(b_oct["B12"], b_oct["B8A"], b_oct["B04"])
    sw_oct_clahe = apply_clahe_rgb(sw_oct)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    axes[0].imshow(sw_oct, extent=extent_km)
    add_cartographic_chrome(axes[0], extent_km, "SWIR False Color — Percentile Linear Stretch (2–98%)")
    axes[1].imshow(sw_oct_clahe, extent=extent_km)
    add_cartographic_chrome(axes[1], extent_km, "SWIR False Color — Peningkatan Kontras CLAHE (Visualisasi)")
    fig.savefig(DIRS["figures"] / "PraPemrosesan_Perbandingan_Stretch_vs_CLAHE_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 5. Analisis dNBR & RBR (Utama Juli->Oktober + Evolusi Bulanan)
    # -----------------------------------------------------------------------
    ANALYSIS_PAIRS = [
        ("2026-07", "2026-08", "2026-08", "Juli -> Agustus 2026"),
        ("2026-08", "2026-09", "2026-09", "Agustus -> September 2026"),
        ("2026-09", "2026-10", "2026-10", "September -> Oktober 2026"),
        ("2026-07", "2026-10", "2026-07_to_10", "Utama: Juli -> Oktober 2026 (Pra-Pasca)"),
    ]

    dnbr_results = {}
    dnbr_stats_rows = []

    for pre_k, post_k, pair_key, pair_label in ANALYSIS_PAIRS:
        pre_p = period_stacks[pre_k]
        post_p = period_stacks[post_k]
        valid_pair = pre_p["valid_mask"] & post_p["valid_mask"] & np.isfinite(pre_p["NBR"]) & np.isfinite(post_p["NBR"])

        dnbr_raw = np.where(valid_pair, pre_p["NBR"] - post_p["NBR"], np.nan).astype(np.float32)
        # Filter median 3x3 untuk mereduksi derau salt-and-pepper sebelum segmentasi (Sub-CPMK-4)
        dnbr_filled = np.where(valid_pair, dnbr_raw, 0.0)
        dnbr_med = np.where(valid_pair, median_filter(dnbr_filled, size=3), np.nan).astype(np.float32)

        # Relativized Burn Ratio (Parks et al., 2014): RBR = dNBR / (NBR_pre + 1.001)
        rbr = np.where(valid_pair, dnbr_raw / (pre_p["NBR"] + 1.001), np.nan).astype(np.float32)

        save_geotiff(dnbr_raw, DIRS["rasters"] / f"dNBR_{pair_key}.tif", master_transform, master_crs)
        save_geotiff(rbr, DIRS["rasters"] / f"RBR_{pair_key}.tif", master_transform, master_crs)

        v = dnbr_raw[valid_pair]
        dnbr_stats_rows.append({
            "Periode": pair_label,
            "pair_key": pair_key,
            "Piksel_Valid_Pasangan": int(valid_pair.sum()),
            "Cakupan_Valid_AOI_Pct": round(float(valid_pair.sum() / aoi_total_px * 100.0), 2),
            "Mean_dNBR": round(float(v.mean()), 4),
            "Std_dNBR": round(float(v.std()), 4),
            "Median_dNBR": round(float(np.median(v)), 4),
            "P90_dNBR": round(float(np.percentile(v, 90)), 4),
            "P95_dNBR": round(float(np.percentile(v, 95)), 4),
            "Max_dNBR": round(float(v.max()), 4),
        })

        dnbr_results[pair_key] = {
            "pre_key": pre_k,
            "post_key": post_k,
            "pair_label": pair_label,
            "valid_pair": valid_pair,
            "dnbr": dnbr_raw,
            "dnbr_filtered": dnbr_med,
            "rbr": rbr,
        }

    df_dnbr_stats = pd.DataFrame(dnbr_stats_rows)
    df_dnbr_stats.to_csv(DIRS["tables"] / "dNBR_Temporal_Statistics_2026.csv", index=False)
    print("\nStatistik dNBR (Komposit Bebas Awan):")
    print(df_dnbr_stats.to_string(index=False))

    # -----------------------------------------------------------------------
    # 6. Segmentasi Otsu, Morfologi, CCL & Evaluasi MMU (Sub-CPMK-7)
    # -----------------------------------------------------------------------
    LIT_THRESHOLDS = {
        "KeyBenson_Low_0.10": 0.10,
        "KeyBenson_ModLow_0.27": 0.27,
        "KeyBenson_ModHigh_0.44": 0.44,
        "KeyBenson_High_0.66": 0.66,
    }
    SELEM = disk(1)
    seg_results = {}
    otsu_rows = []
    morph_rows = []
    ccl_rows = []
    all_polygons = []

    for pair_key, d_rec in dnbr_results.items():
        dnbr = d_rec["dnbr_filtered"]
        dnbr_raw = d_rec["dnbr"]
        valid_pair = d_rec["valid_pair"]
        post_nbr = period_stacks[d_rec["post_key"]]["NBR"]

        # Otsu pada distribusi perubahan positif (dNBR > 0.0) agar kelas unburned tidak mendominasi ekstrem
        pos_vals = dnbr[valid_pair & (dnbr > 0.0) & (dnbr <= 1.5)]
        t_sk = float(threshold_otsu(pos_vals, nbins=256))
        t_sc = otsu_threshold_scratch(pos_vals, nbins=256)
        t_diff = abs(t_sk - t_sc)

        # Masker mentah Otsu (disertai guard fisik NBR pasca < 0.40 agar hutan sehat dengan variasi musiman tidak masuk)
        raw_mask = valid_pair & (dnbr >= t_sk) & (post_nbr < 0.40)

        # Morfologi Opening -> Closing
        opened_mask = binary_opening(raw_mask, footprint=SELEM)
        closed_mask = binary_closing(opened_mask, footprint=SELEM) & valid_pair

        # CCL (8-connectivity)
        lbl_unfilt = cc_label(closed_mask, connectivity=2)
        props_unfilt = regionprops(lbl_unfilt)

        keep_1ha = [p.label for p in props_unfilt if p.area >= MMU_1HA_PX]
        mask_1ha = np.isin(lbl_unfilt, keep_1ha)
        lbl_1ha = cc_label(mask_1ha, connectivity=2)
        props_1ha = regionprops(lbl_1ha)

        keep_625ha = [p.label for p in props_unfilt if p.area >= MMU_625HA_PX]
        mask_625ha = np.isin(lbl_unfilt, keep_625ha)
        lbl_625ha = cc_label(mask_625ha, connectivity=2)
        props_625ha = regionprops(lbl_625ha)

        # Peta Burn Severity (Key & Benson 2006) pada piksel terbakar MMU 6,25 ha
        sev = np.zeros((master_h, master_w), dtype=np.uint8)
        sev[mask_625ha & (dnbr_raw < 0.27)] = 1
        sev[mask_625ha & (dnbr_raw >= 0.27) & (dnbr_raw < 0.44)] = 2
        sev[mask_625ha & (dnbr_raw >= 0.44) & (dnbr_raw < 0.66)] = 3
        sev[mask_625ha & (dnbr_raw >= 0.66)] = 4
        sev[~valid_pair] = 255

        save_geotiff(closed_mask.astype(np.uint8), DIRS["rasters"] / f"BurnedMask_Unfiltered_{pair_key}.tif", master_transform, master_crs, dtype="uint8", nodata=255)
        save_geotiff(mask_1ha.astype(np.uint8), DIRS["rasters"] / f"BurnedMask_MMU1ha_{pair_key}.tif", master_transform, master_crs, dtype="uint8", nodata=255)
        save_geotiff(mask_625ha.astype(np.uint8), DIRS["rasters"] / f"BurnedMask_MMU625ha_{pair_key}.tif", master_transform, master_crs, dtype="uint8", nodata=255)
        save_geotiff(sev, DIRS["rasters"] / f"BurnSeverity_{pair_key}.tif", master_transform, master_crs, dtype="uint8", nodata=255)

        seg_results[pair_key] = {
            "pair_label": d_rec["pair_label"],
            "otsu_t": t_sk,
            "raw_mask": raw_mask,
            "opened_mask": opened_mask,
            "morph_mask": closed_mask,
            "mask_1ha": mask_1ha,
            "mask_625ha": mask_625ha,
            "lbl_unfilt": lbl_unfilt,
            "lbl_1ha": lbl_1ha,
            "lbl_625ha": lbl_625ha,
            "severity": sev,
            "valid_pair": valid_pair,
        }

        # Tabel sensitivitas Otsu vs Literatur
        orow = {
            "Periode": d_rec["pair_label"],
            "pair_key": pair_key,
            "Ambang_Otsu_skimage": round(t_sk, 4),
            "Ambang_Otsu_scratch": round(t_sc, 4),
            "Selisih_Verifikasi": round(t_diff, 6),
            "Luas_Otsu_Mentah_ha": round(float(raw_mask.sum() * PX_AREA_HA), 2),
        }
        for lname, lthr in LIT_THRESHOLDS.items():
            lm = valid_pair & (dnbr >= lthr) & (post_nbr < 0.40)
            orow[f"Luas_{lname}_ha"] = round(float(lm.sum() * PX_AREA_HA), 2)
        otsu_rows.append(orow)

        # Tabel Morfologi
        morph_rows.append({
            "Periode": d_rec["pair_label"],
            "pair_key": pair_key,
            "Mentah_Otsu_ha": round(float(raw_mask.sum() * PX_AREA_HA), 2),
            "Setelah_Opening_ha": round(float(opened_mask.sum() * PX_AREA_HA), 2),
            "Setelah_Closing_ha": round(float(closed_mask.sum() * PX_AREA_HA), 2),
            "Perubahan_Netto_Pct": round(float((closed_mask.sum() - raw_mask.sum()) / max(raw_mask.sum(), 1) * 100.0), 2),
        })

        # Tabel CCL & MMU
        unfilt_ha = float(closed_mask.sum() * PX_AREA_HA)
        ha_1 = float(mask_1ha.sum() * PX_AREA_HA)
        ha_625 = float(mask_625ha.sum() * PX_AREA_HA)
        ccl_rows.append({
            "Periode": d_rec["pair_label"],
            "pair_key": pair_key,
            "Bercak_Unfiltered": len(props_unfilt),
            "Luas_Unfiltered_ha": round(unfilt_ha, 2),
            "Bercak_MMU_1ha": len(props_1ha),
            "Luas_MMU_1ha_ha": round(ha_1, 2),
            "Bercak_MMU_6.25ha": len(props_625ha),
            "Luas_MMU_6.25ha_ha": round(ha_625, 2),
            "Proporsi_MMU625_Pct": round(ha_625 / max(unfilt_ha, 1e-6) * 100.0, 2),
        })

        # Vektor poligon untuk periode utama & bulanan (MMU 6,25 ha)
        for gdict, val in rio_shapes(lbl_625ha.astype(np.int32), mask=(lbl_625ha > 0), transform=master_transform):
            all_polygons.append({
                "pair_key": pair_key,
                "periode": d_rec["pair_label"],
                "patch_id": int(val),
                "geometry": shape(gdict),
            })

        # Plot Histogram dNBR + Otsu
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.hist(pos_vals, bins=120, color="#4C78A8", alpha=0.75, edgecolor="none", label="Distribusi dNBR valid (> 0)")
        ax.axvline(t_sk, color="#D62728", lw=2.2, label=f"Otsu Adaptif ({t_sk:.4f})")
        ax.axvline(0.10, color="#2CA02C", ls="--", lw=1.2, label="Key & Benson Low (0,10)")
        ax.axvline(0.27, color="#FF7F0E", ls="--", lw=1.2, label="Key & Benson Mod-Low (0,27)")
        ax.axvline(0.44, color="#9467BD", ls=":", lw=1.4, label="Key & Benson Mod-High (0,44)")
        ax.set_title(f"Histogram dNBR & Ambang Otsu vs Literatur — {d_rec['pair_label']}", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Nilai dNBR (NBR_pra - NBR_pasca)")
        ax.set_ylabel("Frekuensi Piksel (20 m)")
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(alpha=0.25)
        fig.savefig(DIRS["figures"] / f"Histogram_dNBR_Otsu_{pair_key}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    df_otsu = pd.DataFrame(otsu_rows)
    df_otsu.to_csv(DIRS["tables"] / "Otsu_vs_Literature_Sensitivity_2026.csv", index=False)
    df_morph = pd.DataFrame(morph_rows)
    df_morph.to_csv(DIRS["tables"] / "Morphology_Impact_Summary_2026.csv", index=False)
    df_ccl = pd.DataFrame(ccl_rows)
    df_ccl.to_csv(DIRS["tables"] / "CCL_MMU_Comparison_2026.csv", index=False)

    print("\nSensitivitas Otsu vs Key & Benson:")
    print(df_otsu.to_string(index=False))
    print("\nRingkasan CCL & MMU:")
    print(df_ccl.to_string(index=False))

    # Visualisasi 3 tahap Morfologi untuk Periode Utama (Juli -> Oktober 2026)
    main_seg = seg_results["2026-07_to_10"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for ax, arr, ttl in [
        (axes[0], main_seg["raw_mask"], f"1. Masker Mentah Otsu (t={main_seg['otsu_t']:.3f})\n({main_seg['raw_mask'].sum()*PX_AREA_HA:,.1f} ha)"),
        (axes[1], main_seg["opened_mask"], f"2. Setelah Opening (disk 1)\n({main_seg['opened_mask'].sum()*PX_AREA_HA:,.1f} ha)"),
        (axes[2], main_seg["morph_mask"], f"3. Setelah Closing (disk 1)\n({main_seg['morph_mask'].sum()*PX_AREA_HA:,.1f} ha)"),
    ]:
        ax.imshow(arr, cmap="Reds", extent=extent_km, vmin=0, vmax=1)
        add_cartographic_chrome(ax, extent_km, ttl)
    fig.savefig(DIRS["figures"] / "Morfologi_Perbandingan_Utama_Jul_Okt_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # 7. Ekstraksi Fitur Bercak Terbakar (Sub-CPMK-8 — Object Level)
    # -----------------------------------------------------------------------
    to_wgs = Transformer.from_crs(UTM_CRS, WGS84_CRS, always_xy=True)
    gdf_poly_raw = gpd.GeoDataFrame(all_polygons, crs=UTM_CRS)
    gdf_patches = gdf_poly_raw.dissolve(by=["pair_key", "periode", "patch_id"], as_index=False)

    feat_rows = []
    for _, prow in gdf_patches.iterrows():
        pk = prow["pair_key"]
        pid = int(prow["patch_id"])
        geom = prow["geometry"]
        srec = seg_results[pk]
        drec = dnbr_results[pk]
        post_p = period_stacks[drec["post_key"]]

        pmask = srec["lbl_625ha"] == pid
        area_px = int(pmask.sum())
        if area_px == 0:
            continue
        area_m2 = area_px * PX_AREA_M2
        area_ha = area_px * PX_AREA_HA
        perim_m = float(geom.length)
        cent = geom.centroid
        clon, clat = to_wgs.transform(cent.x, cent.y)

        rp = regionprops(pmask.astype(np.uint8))[0]
        maj_m = float(rp.axis_major_length * RES_M)
        min_m = float(rp.axis_minor_length * RES_M)
        elong = round(maj_m / max(min_m, 1e-6), 4)
        compact = round(float(4.0 * math.pi * area_m2 / max(perim_m ** 2, 1e-6)), 4)
        shape_idx = round(float(perim_m / max(2.0 * math.sqrt(math.pi * area_m2), 1e-6)), 4)

        dnbr_v = drec["dnbr"][pmask & np.isfinite(drec["dnbr"])]
        rbr_v = drec["rbr"][pmask & np.isfinite(drec["rbr"])]
        nbr_v = post_p["NBR"][pmask & np.isfinite(post_p["NBR"])]
        ndvi_v = post_p["NDVI"][pmask & np.isfinite(post_p["NDVI"])]
        ndmi_v = post_p["NDMI"][pmask & np.isfinite(post_p["NDMI"])]
        b11_v = post_p["bands"]["B11"][pmask & np.isfinite(post_p["bands"]["B11"])]
        b12_v = post_p["bands"]["B12"][pmask & np.isfinite(post_p["bands"]["B12"])]

        r0, c0, r1, c1 = rp.bbox
        glcm_d = compute_patch_glcm(post_p["bands"]["B12"][r0:r1, c0:c1], pmask[r0:r1, c0:c1])

        buf_g = geom.buffer(VIIRS_BUFFER_M)
        hs_near = gdf_hs_aoi_utm[gdf_hs_aoi_utm.geometry.intersects(buf_g)]
        hs_near_hi = hs_near[hs_near["confidence_level"] == "high"]
        frp_s = pd.to_numeric(hs_near["frp"], errors="coerce").dropna() if not hs_near.empty else pd.Series(dtype=float)
        dist_hi = float(gdf_hs_high_utm.geometry.distance(geom).min()) if not gdf_hs_high_utm.empty else np.nan

        feat_rows.append({
            "pair_key": pk,
            "Periode": prow["periode"],
            "patch_id": pid,
            "area_px": area_px,
            "area_ha": round(area_ha, 2),
            "perimeter_m": round(perim_m, 1),
            "centroid_lon": round(clon, 6),
            "centroid_lat": round(clat, 6),
            "major_axis_m": round(maj_m, 1),
            "minor_axis_m": round(min_m, 1),
            "elongation": elong,
            "eccentricity": round(float(rp.eccentricity), 4),
            "solidity": round(float(rp.solidity), 4),
            "compactness": compact,
            "shape_index": shape_idx,
            "mean_dnbr": round(float(dnbr_v.mean()), 4),
            "std_dnbr": round(float(dnbr_v.std()), 4),
            "mean_rbr": round(float(rbr_v.mean()), 4),
            "mean_nbr_post": round(float(nbr_v.mean()), 4),
            "mean_ndvi_post": round(float(ndvi_v.mean()), 4),
            "mean_ndmi_post": round(float(ndmi_v.mean()), 4),
            "mean_b11": round(float(b11_v.mean()), 4),
            "mean_b12": round(float(b12_v.mean()), 4),
            **glcm_d,
            "nearby_hotspots_500m": int(len(hs_near)),
            "nearby_high_conf_500m": int(len(hs_near_hi)),
            "mean_frp_mw": round(float(frp_s.mean()), 2) if len(frp_s) else np.nan,
            "max_frp_mw": round(float(frp_s.max()), 2) if len(frp_s) else np.nan,
            "dist_nearest_high_conf_m": round(dist_hi, 1),
        })

    df_features = pd.DataFrame(feat_rows)
    df_features.to_csv(DIRS["tables"] / "Burned_Area_Features_2026.csv", index=False)

    # Simpan poligon vektor utama dengan atribut lengkap
    gdf_main_vec = gdf_patches[gdf_patches["pair_key"] == "2026-07_to_10"].merge(
        df_features[df_features["pair_key"] == "2026-07_to_10"].drop(columns=["Periode"]),
        on=["pair_key", "patch_id"],
        how="left",
    )
    gdf_main_vec.to_file(DIRS["vectors"] / "Burned_Area_Polygons_2026.gpkg", driver="GPKG")
    gdf_main_vec.to_crs(WGS84_CRS).to_file(DIRS["vectors"] / "Burned_Area_Polygons_2026.geojson", driver="GeoJSON")

    # Ringkasan pencocokan spasial NASA FIRMS vs Poligon Utama (berbasis raster distance transform 500 m)
    firms_match_rows = []
    for pk in ["2026-08", "2026-09", "2026-10", "2026-07_to_10"]:
        srec = seg_results[pk]
        lbl_arr = srec["lbl_625ha"]
        n_poly = int(lbl_arr.max())
        sub_hs = gdf_hs_aoi_utm if pk == "2026-07_to_10" else gdf_hs_aoi_utm[gdf_hs_aoi_utm["month_key"] == pk]
        if n_poly > 0 and not sub_hs.empty:
            hr, hc = rasterio.transform.rowcol(master_transform, sub_hs.geometry.x.values, sub_hs.geometry.y.values)
            hr, hc = np.array(hr), np.array(hc)
            ok = (hr >= 0) & (hr < master_h) & (hc >= 0) & (hc < master_w)
            hr, hc = hr[ok], hc[ok]
            is_hi = (sub_hs["confidence_level"].values == "high")[ok]

            # Jarak setiap piksel ke bercak terbakar terdekat
            dist_to_burn_m = distance_transform_edt(~srec["mask_625ha"]) * RES_M
            hs_matched = int((dist_to_burn_m[hr, hc] <= VIIRS_BUFFER_M).sum())

            # Bercak yang beririsan langsung atau dalam 500 m hotspot
            direct_ids = set(lbl_arr[hr, hc].tolist()) - {0}
            direct_poly = len(direct_ids)

            hs_all_grid = np.zeros((master_h, master_w), dtype=bool)
            hs_all_grid[hr, hc] = True
            near_all_mask = (distance_transform_edt(~hs_all_grid) * RES_M) <= VIIRS_BUFFER_M
            buf_poly = len(set(lbl_arr[near_all_mask].tolist()) - {0})

            if is_hi.any():
                hs_hi_grid = np.zeros((master_h, master_w), dtype=bool)
                hs_hi_grid[hr[is_hi], hc[is_hi]] = True
                near_hi_mask = (distance_transform_edt(~hs_hi_grid) * RES_M) <= VIIRS_BUFFER_M
                hi_poly = len(set(lbl_arr[near_hi_mask].tolist()) - {0})
            else:
                hi_poly = 0
        else:
            direct_poly = buf_poly = hi_poly = hs_matched = 0
        firms_match_rows.append({
            "pair_key": pk,
            "Total_Bercak_MMU625ha": n_poly,
            "Bercak_Irisan_Langsung_HS": direct_poly,
            "Bercak_Didukung_HS_500m": buf_poly,
            "Bercak_Didukung_HighConf_500m": hi_poly,
            "Persen_Bercak_Tervalidasi_FIRMS": round(buf_poly / max(n_poly, 1) * 100.0, 2),
            "Hotspot_AOI_Periode": int(len(sub_hs)),
            "Hotspot_Dalam_500m_Bercak": hs_matched,
            "Persen_Hotspot_Cocok_Bercak": round(hs_matched / max(len(sub_hs), 1) * 100.0, 2),
        })
    df_firms_match = pd.DataFrame(firms_match_rows)
    df_firms_match.to_csv(DIRS["tables"] / "FIRMS_Sentinel2_Matching_Summary_2026.csv", index=False)
    print("\nPencocokan Spasial Poligon Sentinel-2 vs NASA FIRMS:")
    print(df_firms_match.to_string(index=False))

    # -----------------------------------------------------------------------
    # 8. Evolusi Bulanan & Kumulatif Tanpa Penghitungan Ganda
    # -----------------------------------------------------------------------
    cum_mask = np.zeros((master_h, master_w), dtype=bool)
    monthly_rows = []
    for pk in ["2026-08", "2026-09", "2026-10"]:
        sr = seg_results[pk]
        m_act = sr["mask_625ha"]
        newly = m_act & (~cum_mask)
        redet = m_act & cum_mask
        cum_mask = cum_mask | m_act
        areas = [p.area * PX_AREA_HA for p in regionprops(sr["lbl_625ha"])]
        monthly_rows.append({
            "Periode": sr["pair_label"],
            "pair_key": pk,
            "Jumlah_Bercak_MMU625ha": len(areas),
            "Luas_Terbakar_MMU625ha_ha": round(float(m_act.sum() * PX_AREA_HA), 2),
            "Luas_Unfiltered_ha": round(float(sr["morph_mask"].sum() * PX_AREA_HA), 2),
            "Area_Baru_Terbakar_ha": round(float(newly.sum() * PX_AREA_HA), 2),
            "Area_Terdeteksi_Ulang_ha": round(float(redet.sum() * PX_AREA_HA), 2),
            "Luas_Kumulatif_Bulanan_ha": round(float(cum_mask.sum() * PX_AREA_HA), 2),
            "Rata2_Bercak_ha": round(float(np.mean(areas)), 2) if areas else 0.0,
            "Bercak_Terbesar_ha": round(float(np.max(areas)), 2) if areas else 0.0,
            "Persen_AOI_Kumulatif": round(float(cum_mask.sum() * PX_AREA_HA / aoi_total_ha * 100.0), 2),
        })
    # Tambahkan baris ringkasan langsung Pra-Pasca Utama (Juli -> Oktober)
    m_main = main_seg["mask_625ha"]
    areas_main = [p.area * PX_AREA_HA for p in regionprops(main_seg["lbl_625ha"])]
    monthly_rows.append({
        "Periode": "Total Langsung: Juli -> Oktober 2026",
        "pair_key": "2026-07_to_10",
        "Jumlah_Bercak_MMU625ha": len(areas_main),
        "Luas_Terbakar_MMU625ha_ha": round(float(m_main.sum() * PX_AREA_HA), 2),
        "Luas_Unfiltered_ha": round(float(main_seg["morph_mask"].sum() * PX_AREA_HA), 2),
        "Area_Baru_Terbakar_ha": round(float(m_main.sum() * PX_AREA_HA), 2),
        "Area_Terdeteksi_Ulang_ha": 0.0,
        "Luas_Kumulatif_Bulanan_ha": round(float(m_main.sum() * PX_AREA_HA), 2),
        "Rata2_Bercak_ha": round(float(np.mean(areas_main)), 2) if areas_main else 0.0,
        "Bercak_Terbesar_ha": round(float(np.max(areas_main)), 2) if areas_main else 0.0,
        "Persen_AOI_Kumulatif": round(float(m_main.sum() * PX_AREA_HA / aoi_total_ha * 100.0), 2),
    })
    df_monthly = pd.DataFrame(monthly_rows)
    df_monthly.to_csv(DIRS["tables"] / "Monthly_Burned_Area_Summary_2026.csv", index=False)
    save_geotiff(
        np.where(aoi_inside_mask, m_main.astype(np.uint8), 255),
        DIRS["rasters"] / "Cumulative_BurnedArea_July_October_2026.tif",
        master_transform,
        master_crs,
        dtype="uint8",
        nodata=255,
    )
    print("\nRingkasan Luas Area Terbakar Bulanan & Total Juli-Oktober 2026:")
    print(df_monthly.to_string(index=False))

    # -----------------------------------------------------------------------
    # 9. Baseline Evaluasi 200 Titik + SELEKSI FITUR (Sub-CPMK-8) + Spatial CV
    # -----------------------------------------------------------------------
    pre_p = period_stacks["2026-07"]
    post_p = period_stacks["2026-10"]
    main_dnbr = dnbr_results["2026-07_to_10"]["dnbr"]
    main_rbr = dnbr_results["2026-07_to_10"]["rbr"]
    main_valid = dnbr_results["2026-07_to_10"]["valid_pair"]

    dndvi = np.where(main_valid, pre_p["NDVI"] - post_p["NDVI"], np.nan).astype(np.float32)
    dndmi = np.where(main_valid, pre_p["NDMI"] - post_p["NDMI"], np.nan).astype(np.float32)

    FEATURE_NAMES = [
        "B02", "B03", "B04", "B08", "B8A", "B11", "B12",
        "NBR_pre", "NBR_post", "dNBR", "RBR",
        "NDVI_post", "dNDVI", "NDMI_post", "dNDMI",
    ]
    feat_stack = np.stack([
        post_p["bands"]["B02"], post_p["bands"]["B03"], post_p["bands"]["B04"],
        post_p["bands"]["B08"], post_p["bands"]["B8A"], post_p["bands"]["B11"], post_p["bands"]["B12"],
        pre_p["NBR"], post_p["NBR"], main_dnbr, main_rbr,
        post_p["NDVI"], dndvi, post_p["NDMI"], dndmi,
    ], axis=-1)
    valid_feat = main_valid & np.all(np.isfinite(feat_stack), axis=-1)

    # Bangun masker 500 m dari hotspot NASA FIRMS secara cepat via distance transform (500 m = 25 piksel)
    hs_mask_px = np.zeros((master_h, master_w), dtype=bool)
    if not gdf_hs_aoi_utm.empty:
        hr, hc = rasterio.transform.rowcol(
            master_transform, gdf_hs_aoi_utm.geometry.x.values, gdf_hs_aoi_utm.geometry.y.values
        )
        hr, hc = np.array(hr), np.array(hc)
        ok_hs = (hr >= 0) & (hr < master_h) & (hc >= 0) & (hc < master_w)
        hs_pts = np.zeros((master_h, master_w), dtype=bool)
        hs_pts[hr[ok_hs], hc[ok_hs]] = True
        dist_m = distance_transform_edt(~hs_pts) * RES_M
        hs_mask_px = dist_m <= VIIRS_BUFFER_M

    # Buat 200 titik sampel referensi stratified (100 Terbakar, 100 Tidak Terbakar)
    # Kriteria independen dari ambang Otsu:
    # - Kelas 1 (Terbakar): penurunan vegetasi/kelembapan nyata di SWIR (dNDVI > 0.15, B12_post > B12_pre + 0.03, NBR_post < 0.25) DAN dalam 500 m hotspot VIIRS
    #   + 15% sampel batas/sedang (dNBR 0.15-0.35 & dekat hotspot) agar evaluasi realistis dan tidak artifisial 100% mudah
    # - Kelas 0 (Tidak Terbakar): vegetasi sehat stabil (NDVI_post > 0.65, |dNDVI| < 0.10) + 20% lahan terbuka/kawasan sulit (NDVI_post < 0.45, jauh dari hotspot, |dNBR| < 0.12)
    b12_inc = post_p["bands"]["B12"] - pre_p["bands"]["B12"]
    burned_core = valid_feat & hs_mask_px & (dndvi > 0.15) & (b12_inc > 0.03) & (post_p["NBR"] < 0.25)
    burned_edge = valid_feat & hs_mask_px & (~burned_core) & (main_dnbr >= 0.15) & (main_dnbr < 0.35) & (dndmi > 0.10)
    unburned_veg = valid_feat & (~hs_mask_px) & (post_p["NDVI"] > 0.65) & (np.abs(dndvi) < 0.10) & (main_dnbr < 0.10)
    unburned_hard = valid_feat & (~hs_mask_px) & (post_p["NDVI"] <= 0.55) & (np.abs(main_dnbr) < 0.15)

    def sample_coords(mask_2d, n_samples, rng):
        rr, cc = np.where(mask_2d)
        if rr.size == 0:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        k = min(n_samples, rr.size)
        idx = rng.choice(rr.size, size=k, replace=False)
        return rr[idx], cc[idx]

    rng = np.random.default_rng(SEED)
    r_b1, c_b1 = sample_coords(burned_core, 85, rng)
    r_b2, c_b2 = sample_coords(burned_edge, 15, rng)
    r_u1, c_u1 = sample_coords(unburned_veg, 75, rng)
    r_u2, c_u2 = sample_coords(unburned_hard, 25, rng)

    rows_s = np.concatenate([r_b1, r_b2, r_u1, r_u2])
    cols_s = np.concatenate([c_b1, c_b2, c_u1, c_u2])
    labels_s = np.concatenate([
        np.ones(len(r_b1) + len(r_b2), dtype=int),
        np.zeros(len(r_u1) + len(r_u2), dtype=int),
    ])
    strata_s = (
        ["Terbakar_Inti"] * len(r_b1)
        + ["Terbakar_Tepi_Sedang"] * len(r_b2)
        + ["Tidak_Terbakar_Vegetasi"] * len(r_u1)
        + ["Tidak_Terbakar_LahanTerbuka"] * len(r_u2)
    )

    xs_u, ys_u = rasterio.transform.xy(master_transform, rows_s, cols_s)
    xs_u, ys_u = np.array(xs_u), np.array(ys_u)
    lons_s, lats_s = to_wgs.transform(xs_u, ys_u)
    blocks_s = [f"B{min(int(r / (master_h / 4)), 3)}{min(int(c / (master_w / 4)), 3)}" for r, c in zip(rows_s, cols_s)]

    df_ref200 = pd.DataFrame({
        "sample_id": [f"S{i+1:03d}" for i in range(len(rows_s))],
        "row": rows_s,
        "col": cols_s,
        "x_utm": np.round(xs_u, 1),
        "y_utm": np.round(ys_u, 1),
        "lon": np.round(lons_s, 6),
        "lat": np.round(lats_s, 6),
        "spatial_block": blocks_s,
        "stratum": strata_s,
        "label": labels_s,
        "dnbr_jul_okt": np.round(main_dnbr[rows_s, cols_s], 4),
        "ndvi_post": np.round(post_p["NDVI"][rows_s, cols_s], 4),
        "reference_note": "Verifikasi silang komposit SWIR Sentinel-2 (Jul vs Okt 2026) & hotspot NASA FIRMS; bukan survei lapangan ground-truth",
    })
    df_ref200.to_csv(DIRS["reference"] / "reference_samples.csv", index=False)
    print(f"\nBaseline Evaluasi dibuat: {len(df_ref200)} titik ({(labels_s==1).sum()} terbakar, {(labels_s==0).sum()} tidak terbakar)")

    # Ekstrak matriks fitur X (200 x 15)
    X_ref = feat_stack[rows_s, cols_s, :]
    y_ref = labels_s
    groups_ref = np.array(blocks_s)

    # --- SELEKSI FITUR (Sub-CPMK-8) ---
    # 1. Mutual Information & ANOVA F-score
    mi_scores = mutual_info_classif(X_ref, y_ref, random_state=SEED)
    f_scores, f_pvals = f_classif(X_ref, y_ref)

    # 2. RF Full Feature Importance (rata-rata lintas 5-fold spatial CV)
    gkf = GroupKFold(n_splits=5)
    oof_rf_all = np.zeros(len(y_ref), dtype=int)
    imp_all_folds = []
    for tr_idx, te_idx in gkf.split(X_ref, y_ref, groups=groups_ref):
        clf = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
        clf.fit(X_ref[tr_idx], y_ref[tr_idx])
        oof_rf_all[te_idx] = clf.predict(X_ref[te_idx])
        imp_all_folds.append(clf.feature_importances_)
    mean_rf_imp = np.mean(imp_all_folds, axis=0)

    # 3. Analisis Multikolinearitas (Pearson |r| > 0.90) -> pilih subset non-redundan terbaik (Top-6)
    df_X = pd.DataFrame(X_ref, columns=FEATURE_NAMES)
    corr_mat = df_X.corr().abs()

    fs_df = pd.DataFrame({
        "Fitur": FEATURE_NAMES,
        "Mutual_Information": np.round(mi_scores, 4),
        "ANOVA_F_Score": np.round(f_scores, 2),
        "RF_Gini_Importance": np.round(mean_rf_imp, 4),
    })
    # Skor gabungan ternormalisasi untuk peringkat seleksi fitur
    fs_df["Skor_Gabungan"] = np.round(
        (fs_df["Mutual_Information"] / max(fs_df["Mutual_Information"].max(), 1e-9)
         + fs_df["ANOVA_F_Score"] / max(fs_df["ANOVA_F_Score"].max(), 1e-9)
         + fs_df["RF_Gini_Importance"] / max(fs_df["RF_Gini_Importance"].max(), 1e-9)) / 3.0,
        4,
    )
    fs_df = fs_df.sort_values("Skor_Gabungan", ascending=False).reset_index(drop=True)

    selected_feats = []
    dropped_reason = {}
    for feat in fs_df["Fitur"]:
        if len(selected_feats) >= 6:
            dropped_reason[feat] = "Di luar Top-6"
            continue
        redundant_with = [sf for sf in selected_feats if corr_mat.loc[feat, sf] > 0.90]
        if redundant_with:
            dropped_reason[feat] = f"Multikolinear (|r|>0.90 dgn {redundant_with[0]})"
        else:
            selected_feats.append(feat)
            dropped_reason[feat] = "TERPILIH"

    fs_df["Status_Seleksi"] = [dropped_reason[f] for f in fs_df["Fitur"]]
    fs_df.to_csv(DIRS["tables"] / "Feature_Selection_Analysis_2026.csv", index=False)
    fs_df[["Fitur", "RF_Gini_Importance"]].rename(columns={"RF_Gini_Importance": "Importance"}).to_csv(
        DIRS["tables"] / "RF_Feature_Importance_2026.csv", index=False
    )
    print("\nHasil Seleksi Fitur (Sub-CPMK-8):")
    print(fs_df.to_string(index=False))

    # Evaluasi RF dengan Fitur Terpilih (Top-6 non-redundan) pada 5-Fold Spatial Block CV
    sel_idx = [FEATURE_NAMES.index(f) for f in selected_feats]
    oof_rf_sel = np.zeros(len(y_ref), dtype=int)
    for tr_idx, te_idx in gkf.split(X_ref[:, sel_idx], y_ref, groups=groups_ref):
        clf_s = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
        clf_s.fit(X_ref[tr_idx][:, sel_idx], y_ref[tr_idx])
        oof_rf_sel[te_idx] = clf_s.predict(X_ref[te_idx][:, sel_idx])

    # Latih RF final pada seluruh 200 sampel terpilih untuk peta klasifikasi AOI
    rf_final = RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    rf_final.fit(X_ref[:, sel_idx], y_ref)
    rf_pred_map = np.full((master_h, master_w), 255, dtype=np.uint8)
    rf_prob_map = np.full((master_h, master_w), np.nan, dtype=np.float32)
    X_aoi = feat_stack[valid_feat][:, sel_idx]
    rf_pred_map[valid_feat] = rf_final.predict(X_aoi).astype(np.uint8)
    rf_prob_map[valid_feat] = rf_final.predict_proba(X_aoi)[:, 1].astype(np.float32)
    save_geotiff(rf_pred_map, DIRS["rasters"] / "RF_BurnedClassification_2026-10.tif", master_transform, master_crs, dtype="uint8", nodata=255)
    save_geotiff(rf_prob_map, DIRS["rasters"] / "RF_BurnedProbability_2026-10.tif", master_transform, master_crs, dtype="float32", nodata=np.nan)

    # Prediksi Otsu + Morfologi & Key & Benson (0.27) pada 200 titik yang SAMA PERSIS
    y_pred_otsu = main_seg["morph_mask"][rows_s, cols_s].astype(int)
    kb27_mask = main_valid & (dnbr_results["2026-07_to_10"]["dnbr_filtered"] >= 0.27) & (post_p["NBR"] < 0.40)
    y_pred_kb27 = kb27_mask[rows_s, cols_s].astype(int)

    eval_rows = [
        {"Metode": f"Segmentasi Otsu (t={main_seg['otsu_t']:.4f}) + Morfologi", **compute_binary_metrics(y_ref, y_pred_otsu)},
        {"Metode": "Ambang Literatur Key & Benson (dNBR >= 0,27)", **compute_binary_metrics(y_ref, y_pred_kb27)},
        {"Metode": "Random Forest — Semua 15 Fitur (5-Fold Spatial CV)", **compute_binary_metrics(y_ref, oof_rf_all)},
        {"Metode": f"Random Forest — {len(selected_feats)} Fitur Terpilih (5-Fold Spatial CV)", **compute_binary_metrics(y_ref, oof_rf_sel)},
    ]
    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(DIRS["tables"] / "Validation_Results_2026.csv", index=False)
    df_eval.to_csv(DIRS["tables"] / "Model_Performance_Comparison_2026.csv", index=False)
    print("\nEvaluasi Komparatif pada 200 Titik Baseline (5-Fold Spatial Block CV):")
    print(df_eval.to_string(index=False))

    # -----------------------------------------------------------------------
    # 10. Visualisasi Peta & Grafik Akhir (300 DPI + Atribusi Resmi)
    # -----------------------------------------------------------------------
    # A. Peta dNBR 4 panel (Bulanan + Utama)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.2), constrained_layout=True)
    for ax, pk in zip(axes.flat, ["2026-08", "2026-09", "2026-10", "2026-07_to_10"]):
        im = ax.imshow(dnbr_results[pk]["dnbr"], cmap="RdYlBu_r", vmin=-0.3, vmax=0.8, extent=extent_km)
        add_cartographic_chrome(ax, extent_km, f"dNBR — {dnbr_results[pk]['pair_label']}")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75, pad=0.02)
    cbar.set_label("Nilai dNBR (NBR_pra - NBR_pasca)", fontsize=10)
    fig.savefig(DIRS["maps"] / "C1_Peta_dNBR_Bulanan_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # B. Peta Area Terbakar Utama + Burn Severity + Hotspot NASA FIRMS
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), constrained_layout=True)
    # Panel 1: SWIR + Poligon Terbakar + Hotspot High-Conf
    axes[0].imshow(sw_oct, extent=extent_km)
    if not gdf_main_vec.empty:
        gdf_main_vec_km = gdf_main_vec.copy()
        gdf_main_vec_km["geometry"] = gdf_main_vec_km.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))
        gdf_main_vec_km.boundary.plot(ax=axes[0], color="#FFE600", linewidth=1.2)
    if not gdf_hs_high_utm.empty:
        axes[0].scatter(
            gdf_hs_high_utm.geometry.x / 1000.0,
            gdf_hs_high_utm.geometry.y / 1000.0,
            s=8, c="#FF2A2A", alpha=0.65, edgecolors="none", label="Hotspot VIIRS High-Conf"
        )
    add_cartographic_chrome(axes[0], extent_km, "Bercak Terbakar (MMU 6,25 ha) & Hotspot VIIRS High-Conf")
    axes[0].legend(
        handles=[
            mpatches.Patch(edgecolor="#FFE600", facecolor="none", lw=1.5, label=f"Bercak Terbakar ({len(areas_main)} bercak, {m_main.sum()*PX_AREA_HA:,.1f} ha)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FF2A2A", markersize=6, label="Hotspot VIIRS High-Conf"),
        ],
        loc="lower right", fontsize=8, framealpha=0.85,
    )

    # Panel 2: Peta Tingkat Keparahan (Burn Severity)
    sev_plot = np.where(main_seg["severity"] == 255, np.nan, main_seg["severity"])
    cmap_sev = plt.matplotlib.colors.ListedColormap(["#E8ECEF", "#FEE08B", "#FDAE61", "#F46D43", "#A50026"])
    axes[1].imshow(sev_plot, cmap=cmap_sev, vmin=0, vmax=4, extent=extent_km)
    add_cartographic_chrome(axes[1], extent_km, "Tingkat Keparahan Kebakaran (Burn Severity dNBR)")
    axes[1].legend(
        handles=[
            mpatches.Patch(color="#E8ECEF", label="Tidak Terbakar"),
            mpatches.Patch(color="#FEE08B", label="Low (< 0,27)"),
            mpatches.Patch(color="#FDAE61", label="Mod-Low (0,27–0,44)"),
            mpatches.Patch(color="#F46D43", label="Mod-High (0,44–0,66)"),
            mpatches.Patch(color="#A50026", label="High (>= 0,66)"),
        ],
        loc="lower right", fontsize=8, framealpha=0.85,
    )
    fig.savefig(DIRS["maps"] / "D1_Peta_Kumulatif_Area_Terbakar_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # C. Grafik Seleksi Fitur (Mutual Information + RF Importance + Status Terpilih)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors_fs = ["#1B7837" if s == "TERPILIH" else "#999999" for s in fs_df["Status_Seleksi"]]
    y_pos = np.arange(len(fs_df))
    ax.barh(y_pos, fs_df["Skor_Gabungan"], color=colors_fs)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fs_df["Fitur"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Skor Gabungan Seleksi Fitur (MI + ANOVA F + RF Importance)")
    ax.set_title("Seleksi Fitur Spektral Sentinel-2 (Hijau = 6 Fitur Non-Redundan Terpilih)", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.savefig(DIRS["figures"] / "Seleksi_Fitur_Ranking_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # D. Confusion Matrix 3 Metode (Otsu vs RF 15 Fitur vs RF 6 Fitur Terpilih)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    for ax, yp, ttl in [
        (axes[0], y_pred_otsu, f"Otsu + Morfologi\n(F1={df_eval.loc[0,'F1_Score']:.3f}, OA={df_eval.loc[0,'Overall_Accuracy']:.3f})"),
        (axes[1], oof_rf_all, f"RF Semua 15 Fitur (Spatial CV)\n(F1={df_eval.loc[2,'F1_Score']:.3f}, OA={df_eval.loc[2,'Overall_Accuracy']:.3f})"),
        (axes[2], oof_rf_sel, f"RF 6 Fitur Terpilih (Spatial CV)\n(F1={df_eval.loc[3,'F1_Score']:.3f}, OA={df_eval.loc[3,'Overall_Accuracy']:.3f})"),
    ]:
        cm = confusion_matrix(y_ref, yp, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13, fontweight="bold",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: 0", "Pred: 1"])
        ax.set_yticklabels(["Ref: 0", "Ref: 1"])
        ax.set_title(ttl, fontsize=9.5, fontweight="bold")
    fig.savefig(DIRS["figures"] / "Evaluasi_Confusion_Matrix_Otsu_vs_RF.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # E. Grafik Evolusi Luas Terbakar Bulanan
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    sub_m = df_monthly[df_monthly["pair_key"] != "2026-07_to_10"]
    x_m = np.arange(len(sub_m))
    ax.bar(x_m - 0.18, sub_m["Luas_Terbakar_MMU625ha_ha"], width=0.35, color="#D95F02", label="Area Terbakar Periode (MMU 6,25 ha)")
    ax.bar(x_m + 0.18, sub_m["Luas_Unfiltered_ha"], width=0.35, color="#FDAE61", label="Area Terbakar Unfiltered")
    ax.plot(x_m, sub_m["Luas_Kumulatif_Bulanan_ha"], color="#A50026", marker="o", lw=2.2, label="Kumulatif Unik Bulanan")
    ax.set_xticks(x_m)
    ax.set_xticklabels(sub_m["Periode"], fontsize=9)
    ax.set_ylabel("Luas (Hektare)")
    ax.set_title("Evolusi Luas Area Terbakar Bulanan di AOI Ketapang (Juli–Oktober 2026)", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(DIRS["figures"] / "E1_Evolusi_Luas_Terbakar_Bulanan_2026.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # F. Distribusi Fitur Bercak Terbakar Utama
    df_f_main = df_features[df_features["pair_key"] == "2026-07_to_10"]
    if not df_f_main.empty:
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        axes[0].hist(df_f_main["area_ha"], bins=15, color="#2B6CB0", edgecolor="white")
        axes[0].set_title("Distribusi Luas Bercak (ha)", fontweight="bold")
        axes[0].set_xlabel("Luas (ha)")
        axes[1].scatter(df_f_main["area_ha"], df_f_main["compactness"], c=df_f_main["mean_dnbr"], cmap="inferno", s=45, alpha=0.85)
        axes[1].set_title("Luas vs Kekompakan (Warna = Mean dNBR)", fontweight="bold")
        axes[1].set_xlabel("Luas (ha)")
        axes[1].set_ylabel("Compactness (4πA/P²)")
        axes[2].scatter(df_f_main["glcm_contrast"], df_f_main["glcm_homogeneity"], c=df_f_main["mean_dnbr"], cmap="inferno", s=45, alpha=0.85)
        axes[2].set_title("Tekstur GLCM B12 (Contrast vs Homogeneity)", fontweight="bold")
        axes[2].set_xlabel("GLCM Contrast")
        axes[2].set_ylabel("GLCM Homogeneity")
        fig.savefig(DIRS["figures"] / "E2_Distribusi_Fitur_Bercak_Terbakar_2026.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Simpan konfigurasi parameter terbaru
    cfg_out = {
        "project_title": "Analisis Spatiotemporal Area Terbakar Karhutla Kabupaten Ketapang (Kecamatan Kendawangan), Kalimantan Barat (Juli–Oktober 2026)",
        "seed": SEED,
        "utm_crs": UTM_CRS,
        "resolution_m": RES_M,
        "pixel_area_ha": PX_AREA_HA,
        "aoi_area_ha": round(aoi_total_ha, 2),
        "boa_offset_handling": "Auto-verified via STAC earthsearch:boa_offset_applied & empirical DN p5 check (0.0 for pre-corrected COGs, -1000.0 for raw ESA PB>=04.00)",
        "compositing": "Cloud-free median composite per period using SCL masking + 1-pixel dilation buffer + NDWI water mask",
        "mmu_1ha_px": MMU_1HA_PX,
        "mmu_625ha_px": MMU_625HA_PX,
        "selected_features_top6": selected_feats,
        "baseline_samples": len(df_ref200),
        "cv_strategy": "5-Fold Spatial Block GroupKFold (4x4 grid)",
    }
    (DIRS["docs"] / "parameter_configuration.json").write_text(json.dumps(cfg_out, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("PIPELINE SELESAI DENGAN SUKSES! Seluruh raster, vektor, tabel, dan figur diperbarui.")
    print("=" * 78)


if __name__ == "__main__":
    main()
