"""Stage 1 — Image Acquisition: AOI verification, Colab-compatible STAC COG download, and AOI context map."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds

from . import ATTRIBUTION, REQUIRED_BANDS, SCENES

# Verified public AWS Earth Search Sentinel-2 L2A COG sources (matching Copernicus .SAFE products)
UTM_BOUNDS = (413240.0, 9773380.0, 431060.0, 9791100.0)
COG_BASE_URLS = {
    "pre_20260709": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/49/M/DT/2026/7/S2B_49MDT_20260709_0_L2A",
    "post_20261002": "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/49/M/DT/2026/10/S2C_49MDT_20261002_0_L2A",
}

DEFAULT_AOI_GEOJSON = {
    "type": "FeatureCollection",
    "name": "study_area_matan_hilir_selatan",
    "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
    "features": [
        {
            "type": "Feature",
            "properties": {
                "name": "AOI Kecamatan Matan Hilir Selatan",
                "subdistrict": "Matan Hilir Selatan",
                "regency": "Ketapang",
                "province": "Kalimantan Barat",
                "country": "Indonesia",
                "width_km": 17.801,
                "height_km": 17.692,
                "area_ha": 31493.11,
                "perimeter_km": 70.985,
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[110.22, -2.05], [110.38, -2.05], [110.38, -1.89], [110.22, -1.89], [110.22, -2.05]]],
            },
        }
    ],
}


def ensure_aoi_geojson(aoi_path: str | Path) -> gpd.GeoDataFrame:
    """Load AOI GeoJSON, creating the verified study-area polygon if running standalone in Colab."""
    aoi_path = Path(aoi_path)
    if not aoi_path.exists():
        aoi_path.parent.mkdir(parents=True, exist_ok=True)
        aoi_path.write_text(json.dumps(DEFAULT_AOI_GEOJSON, indent=2), encoding="utf-8")
    return gpd.read_file(aoi_path)


def verify_or_download_imagery(
    data_raw_dir: str | Path,
    auto_download: bool = True,
) -> Tuple[int, float]:
    """Verify all 14 AOI-clipped GeoTIFFs; optionally download missing COGs directly for Colab."""
    data_raw_dir = Path(data_raw_dir)
    missing: List[Tuple[str, str, int, Path]] = []

    for sc in SCENES:
        for band, res in REQUIRED_BANDS:
            fp = data_raw_dir / sc / f"{sc}_{band}_{res}m.tif"
            if not fp.exists():
                missing.append((sc, band, res, fp))

    if missing:
        if not auto_download:
            raise FileNotFoundError(f"Missing {len(missing)} raster files: {[str(m[3]) for m in missing]}")
        print(f"Mengunduh {len(missing)} berkas GeoTIFF AOI langsung dari AWS Earth Search Sentinel-2 L2A COG...")
        for sc, band, res, fp in missing:
            fp.parent.mkdir(parents=True, exist_ok=True)
            url = f"{COG_BASE_URLS[sc]}/{band}.tif"
            with rasterio.open(url) as src:
                win = from_bounds(*UTM_BOUNDS, src.transform)
                data = src.read(1, window=win)
                profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    height=data.shape[0],
                    width=data.shape[1],
                    transform=src.window_transform(win),
                    compress="deflate",
                )
                with rasterio.open(fp, "w", **profile) as dst:
                    dst.write(data, 1)
            print(f"  [OK] {fp.name} ({fp.stat().st_size / 1e6:.2f} MB)")

    total_bytes = sum(
        (data_raw_dir / sc / f"{sc}_{b}_{r}m.tif").stat().st_size
        for sc in SCENES
        for b, r in REQUIRED_BANDS
    )
    return len(SCENES) * len(REQUIRED_BANDS), total_bytes / 1e6


def load_scene_inventory(project_root: str | Path) -> pd.DataFrame:
    """Load the official scene inventory CSV from metadata/ or data/."""
    root = Path(project_root)
    for rel in ["metadata/scene_inventory.csv", "data/scene_inventory.csv"]:
        p = root / rel
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError("scene_inventory.csv tidak ditemukan pada metadata/ maupun data/.")


def plot_aoi_context_map(
    data_raw_dir: str | Path,
    aoi_gdf: gpd.GeoDataFrame,
    save_path: str | Path,
    show: bool = True,
) -> Path:
    """Generate the Stage 1 AOI location map overlaid on pre-fire 10 m True Color RGB."""
    data_raw_dir = Path(data_raw_dir)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_bands = []
    rgb_bounds = None
    for b in ["B04", "B03", "B02"]:
        with rasterio.open(data_raw_dir / "pre_20260709" / f"pre_20260709_{b}_10m.tif") as src:
            arr = src.read(1).astype(np.float32) / 10000.0
            rgb_bands.append(arr)
            rgb_bounds = src.bounds

    rgb = np.dstack(rgb_bands)
    rgb_norm = np.zeros_like(rgb)
    for i in range(3):
        lo, hi = np.percentile(rgb[:, :, i], [2, 98])
        rgb_norm[:, :, i] = np.clip((rgb[:, :, i] - lo) / (hi - lo + 1e-6), 0, 1)

    fig, ax = plt.subplots(figsize=(8, 7.2))
    ax.imshow(
        rgb_norm,
        extent=[rgb_bounds.left, rgb_bounds.right, rgb_bounds.bottom, rgb_bounds.top],
        origin="upper",
    )
    aoi_utm = aoi_gdf.to_crs(epsg=32749)
    aoi_utm.boundary.plot(ax=ax, color="crimson", linewidth=2.4, label="Batas AOI (17,80 × 17,69 km)")

    pad = 450
    ax.set_xlim(rgb_bounds.left - pad, rgb_bounds.right + pad)
    ax.set_ylim(rgb_bounds.bottom - pad, rgb_bounds.top + pad)

    # Scale bar 5 km
    sb_x0, sb_y0 = rgb_bounds.left + 800, rgb_bounds.bottom + 800
    ax.plot([sb_x0, sb_x0 + 5000], [sb_y0, sb_y0], color="white", linewidth=4)
    ax.text(sb_x0 + 2500, sb_y0 + 380, "5 km", color="white", ha="center", fontweight="bold", fontsize=9.5)

    # Info box
    ax.text(
        0.03,
        0.96,
        "Kec. Matan Hilir Selatan, Kab. Ketapang\nKalimantan Barat | Luas: 31.493,11 ha\nCitra Pra-Kebakaran RGB (2026-07-09)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="crimson", alpha=0.9),
    )

    # North arrow
    ax.annotate(
        "U",
        xy=(0.93, 0.14),
        xytext=(0.93, 0.05),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="black",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=2),
        bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", alpha=0.88, edgecolor="none"),
    )

    ax.set_title("Peta Lokasi AOI — Sentinel-2 L2A True Color (EPSG:32749 / UTM 49S)", fontweight="bold")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.grid(True, linestyle="--", alpha=0.35, color="white")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path
