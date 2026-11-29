"""Stage 3 — Image Preprocessing: 20 m harmonization, BOA calibration, SCL masking, and PIF temporal normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling

from . import ATTRIBUTION
from .exploration import stretch_composite


def load_harmonized_20m(data_raw_dir: str | Path, scene_dir: str, band: str, is_scl: bool = False):
    """Load a Sentinel-2 band harmonized to the native 20 m SWIR grid (886 x 891, EPSG:32749).

    - 10 m bands (B02, B03, B04, B08) are aggregated using average resampling (2x2 -> 1 pixel).
    - 20 m bands (B11, B12, SCL) are kept at native resolution.
    - Continuous bands are scaled using ``DN / 10000.0`` (clipped to ``[0, 1]``) because
      AWS Earth Search COGs already apply the BOA offset (``earthsearch:boa_offset_applied=True``).
    """
    res = 20 if band in ("B11", "B12", "SCL") else 10
    fp = Path(data_raw_dir) / scene_dir / f"{scene_dir}_{band}_{res}m.tif"
    with rasterio.open(fp) as src:
        crs = src.crs
        tf = src.transform
        if res == 20:
            arr = src.read(1)
        else:
            arr = src.read(
                1,
                out_shape=(src.height // 2, src.width // 2),
                resampling=Resampling.average,
            )
            tf = rasterio.Affine(tf.a * 2, tf.b, tf.c, tf.d, tf.e * 2, tf.f)
    if is_scl:
        return arr, tf, crs
    refl = np.clip(arr.astype(np.float32) / 10000.0, 0.0, 1.0)
    return refl, tf, crs


def preprocess_scene_pair(data_raw_dir: str | Path) -> Dict:
    """Execute full Stage 3 preprocessing on pre-fire (2026-07-09) and post-fire (2026-10-02) scenes."""
    pre, post = {}, {}
    tf20, crs20 = None, None
    for b in ["B02", "B03", "B04", "B08", "B11", "B12"]:
        pre[b], tf20, crs20 = load_harmonized_20m(data_raw_dir, "pre_20260709", b)
        post[b], tf20_p, crs20_p = load_harmonized_20m(data_raw_dir, "post_20261002", b)
        assert pre[b].shape == post[b].shape == (886, 891), f"Shape mismatch on {b}!"
        assert tf20 == tf20_p and crs20 == crs20_p, f"Spatial alignment mismatch on {b}!"

    scl_pre, _, _ = load_harmonized_20m(data_raw_dir, "pre_20260709", "SCL", is_scl=True)
    scl_post, _, _ = load_harmonized_20m(data_raw_dir, "post_20261002", "SCL", is_scl=True)

    # SCL masking: 0=NoData, 3=Cloud Shadow, 8=Cloud Med, 9=Cloud High, 10=Thin Cirrus; 6=Water
    cloud_mask = np.isin(scl_pre, [0, 3, 8, 9, 10]) | np.isin(scl_post, [0, 3, 8, 9, 10])
    water_mask = (scl_pre == 6) | (scl_post == 6)
    valid_land = (~cloud_mask) & (~water_mask)

    # Unsupervised Pseudo-Invariant Vegetation (PIF) mask for Key & Benson (2006) dNBR_offset
    pif_veg_mask = (scl_pre == 4) & (scl_post == 4) & valid_land

    return {
        "pre": pre,
        "post": post,
        "scl_pre": scl_pre,
        "scl_post": scl_post,
        "cloud_mask": cloud_mask,
        "water_mask": water_mask,
        "valid_land": valid_land,
        "pif_veg_mask": pif_veg_mask,
        "transform": tf20,
        "crs": crs20,
    }


def plot_preprocessing_evidence(
    prep: Dict,
    out_dir: str | Path,
    show: bool = True,
) -> Path:
    """Visual before-and-after evidence of SCL cloud/water masking and contrast stretching."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre, post, valid_land = prep["pre"], prep["post"], prep["valid_land"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    # Panel 1: Post-fire SWIR before masking (raw linear reflectance clipped 0..0.4)
    raw_lin = np.clip(np.dstack([post["B12"], post["B08"], post["B04"]]) / 0.4, 0, 1)
    axes[0].imshow(raw_lin)
    axes[0].set_title("Sebelum Peregangan & Masking\n(SWIR Pasca-Kebakaran Linear 0–0,4)")

    # Panel 2: Post-fire SWIR with 2-98% visualization stretch (before masking)
    swir_stretched = stretch_composite(post["B12"], post["B08"], post["B04"])
    axes[1].imshow(swir_stretched)
    axes[1].set_title("Sesudah Peregangan Kontras 2–98%\n(Hanya untuk Visualisasi)")

    # Panel 3: Post-fire SWIR after SCL Cloud/Shadow/Water Masking
    swir_masked = swir_stretched.copy()
    swir_masked[prep["cloud_mask"]] = [0.0, 0.85, 1.0]  # cyan for cloud/shadow
    swir_masked[prep["water_mask"]] = [0.1, 0.25, 0.9]  # blue for water
    axes[2].imshow(swir_masked)
    axes[2].set_title(
        f"Sesudah Masking SCL\n(Awan/Bayangan={prep['cloud_mask'].mean()*100:.2f}% Sian, Air={prep['water_mask'].mean()*100:.2f}% Biru)"
    )

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    save_path = out_dir / "01_preprocessing_before_after.png"
    plt.savefig(save_path, dpi=150)
    plt.show() if show else plt.close(fig)
    return save_path
