"""Stage 2 — Dataset Exploration: Raw DN & BOA reflectance audit, SCL distribution, histograms, and composites."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from . import ATTRIBUTION, REQUIRED_BANDS, SCENES


def load_raw_band(data_raw_dir: str | Path, scene_dir: str, band: str, res: int):
    """Read a raw Sentinel-2 GeoTIFF band without modifying pixel values."""
    fp = Path(data_raw_dir) / scene_dir / f"{scene_dir}_{band}_{res}m.tif"
    with rasterio.open(fp) as src:
        return src.read(1), src.transform, src.crs, src.nodata


def compute_band_statistics(data_raw_dir: str | Path, save_csv: str | Path | None = None) -> pd.DataFrame:
    """Compute comprehensive per-band raw DN and calibrated BOA reflectance (DN/10000) statistics.

    Note: AWS Earth Search Sentinel-2 L2A COGs have ``earthsearch:boa_offset_applied = True``,
    meaning the PB >= 04.00 +1000 offset has already been removed. True surface reflectance is
    therefore ``clip(DN / 10000.0, 0, 1)``.
    """
    rows: List[Dict] = []
    for sc in SCENES:
        scl_raw, _, _, _ = load_raw_band(data_raw_dir, sc, "SCL", 20)
        cloud_shadow_pct = float(np.mean(np.isin(scl_raw, [3, 8, 9, 10])) * 100.0)
        for band, res in REQUIRED_BANDS:
            if band == "SCL":
                continue
            arr, _, _, _ = load_raw_band(data_raw_dir, sc, band, res)
            nodata_cnt = int(np.sum(arr == 0))
            valid_dn = arr[arr > 0]
            refl = np.clip(valid_dn.astype(np.float32) / 10000.0, 0.0, 1.0)
            rows.append(
                {
                    "scene": sc,
                    "band": band,
                    "res_m": res,
                    "shape": f"{arr.shape[0]}x{arr.shape[1]}",
                    "dtype": str(arr.dtype),
                    "dn_p05": int(np.percentile(valid_dn, 5)),
                    "dn_median": int(np.median(valid_dn)),
                    "dn_p95": int(np.percentile(valid_dn, 95)),
                    "min_refl": round(float(refl.min()), 4),
                    "max_refl": round(float(refl.max()), 4),
                    "mean_refl": round(float(refl.mean()), 4),
                    "median_refl": round(float(np.median(refl)), 4),
                    "std_refl": round(float(refl.std()), 4),
                    "p05_refl": round(float(np.percentile(refl, 5)), 4),
                    "p95_refl": round(float(np.percentile(refl, 95)), 4),
                    "valid_px": int(valid_dn.size),
                    "nodata_px": nodata_cnt,
                    "aoi_cloud_shadow_pct": round(cloud_shadow_pct, 2),
                }
            )
    df = pd.DataFrame(rows)
    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)
    return df


def compute_scl_summary(data_raw_dir: str | Path) -> pd.DataFrame:
    """Summarize Scene Classification Layer (SCL) pixel classes for both dates."""
    scl_labels = {
        0: "No Data",
        1: "Saturated/Defective",
        2: "Dark Area / Cast Shadow",
        3: "Cloud Shadow",
        4: "Vegetation",
        5: "Not Vegetated / Bare",
        6: "Water",
        7: "Unclassified",
        8: "Cloud Medium Prob",
        9: "Cloud High Prob",
        10: "Thin Cirrus",
        11: "Snow/Ice",
    }
    rows = []
    for sc in SCENES:
        scl, _, _, _ = load_raw_band(data_raw_dir, sc, "SCL", 20)
        total = scl.size
        for code, name in scl_labels.items():
            cnt = int(np.sum(scl == code))
            if cnt > 0:
                rows.append(
                    {
                        "scene": sc,
                        "scl_code": code,
                        "class_name": name,
                        "pixels": cnt,
                        "percent": round(cnt / total * 100.0, 2),
                    }
                )
    return pd.DataFrame(rows)


def stretch_composite(r: np.ndarray, g: np.ndarray, b: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    """Percentile contrast stretch strictly for visual display (never for numerical indices)."""
    rgb = np.dstack([r, g, b]).astype(np.float32)
    out = np.zeros_like(rgb)
    for i in range(3):
        lo, hi = np.percentile(rgb[:, :, i], [p_low, p_high])
        out[:, :, i] = np.clip((rgb[:, :, i] - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return out


def plot_exploration_figures(
    data_raw_dir: str | Path,
    stats_df: pd.DataFrame,
    out_dir: str | Path,
    show: bool = True,
) -> Dict[str, Path]:
    """Generate three analytical Stage 2 visualizations: histograms, spectral profiles, and raw RGB/SWIR."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spectral_bands = [("B02", 10), ("B03", 10), ("B04", 10), ("B08", 10), ("B11", 20), ("B12", 20)]

    # 1. Per-band reflectance histograms
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (b, res) in zip(axes.ravel(), spectral_bands):
        pre_arr, _, _, _ = load_raw_band(data_raw_dir, "pre_20260709", b, res)
        post_arr, _, _, _ = load_raw_band(data_raw_dir, "post_20261002", b, res)
        r_pre = np.clip(pre_arr[pre_arr > 0].astype(np.float32) / 10000.0, 0.0, 0.6)
        r_post = np.clip(post_arr[post_arr > 0].astype(np.float32) / 10000.0, 0.0, 0.6)
        ax.hist(r_pre, bins=60, alpha=0.55, density=True, label="Pra (2026-07-09)", color="seagreen")
        ax.hist(r_post, bins=60, alpha=0.55, density=True, label="Pasca (2026-10-02)", color="firebrick")
        ax.set_title(f"Kanal {b} ({res} m)")
        ax.set_xlabel("Reflektans Permukaan (BOA)")
        ax.set_ylabel("Kepadatan")
        ax.legend(fontsize=8)
    plt.suptitle("Distribusi Reflektans Permukaan per Kanal (Pra vs Pasca Kebakaran)", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    p_hist = out_dir / "01_band_histograms.png"
    plt.savefig(p_hist, dpi=150)
    plt.show() if show else plt.close(fig)

    # 2. Mean & median spectral profile comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b_names = [b for b, _ in spectral_bands]
    pre_df = stats_df[stats_df["scene"] == "pre_20260709"]
    post_df = stats_df[stats_df["scene"] == "post_20261002"]
    ax.plot(b_names, pre_df["mean_refl"].values, "o-", color="seagreen", linewidth=2.2, label="Pra-kebakaran Mean (2026-07-09)")
    ax.plot(b_names, post_df["mean_refl"].values, "s-", color="firebrick", linewidth=2.2, label="Pasca-kebakaran Mean (2026-10-02)")
    ax.plot(b_names, pre_df["median_refl"].values, "o:", color="mediumseagreen", linewidth=1.5, label="Pra-kebakaran Median")
    ax.plot(b_names, post_df["median_refl"].values, "s:", color="salmon", linewidth=1.5, label="Pasca-kebakaran Median")
    ax.set_title("Profil Spektral Rata-rata & Median Reflektans Sentinel-2 L2A", fontweight="bold")
    ax.set_xlabel("Kanal Spektral")
    ax.set_ylabel("Reflektans Permukaan (BOA)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_prof = out_dir / "02_spectral_profile.png"
    plt.savefig(p_prof, dpi=150)
    plt.show() if show else plt.close(fig)

    # 3. Raw pre- vs post-fire RGB & SWIR false-color composites (downsampled 2x for 10m bands)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    b04_pre = load_raw_band(data_raw_dir, "pre_20260709", "B04", 10)[0][::2, ::2] / 10000.0
    b03_pre = load_raw_band(data_raw_dir, "pre_20260709", "B03", 10)[0][::2, ::2] / 10000.0
    b02_pre = load_raw_band(data_raw_dir, "pre_20260709", "B02", 10)[0][::2, ::2] / 10000.0
    b08_pre = load_raw_band(data_raw_dir, "pre_20260709", "B08", 10)[0][::2, ::2] / 10000.0
    b12_pre = load_raw_band(data_raw_dir, "pre_20260709", "B12", 20)[0] / 10000.0

    b04_post = load_raw_band(data_raw_dir, "post_20261002", "B04", 10)[0][::2, ::2] / 10000.0
    b03_post = load_raw_band(data_raw_dir, "post_20261002", "B03", 10)[0][::2, ::2] / 10000.0
    b02_post = load_raw_band(data_raw_dir, "post_20261002", "B02", 10)[0][::2, ::2] / 10000.0
    b08_post = load_raw_band(data_raw_dir, "post_20261002", "B08", 10)[0][::2, ::2] / 10000.0
    b12_post = load_raw_band(data_raw_dir, "post_20261002", "B12", 20)[0] / 10000.0

    axes[0, 0].imshow(stretch_composite(b04_pre, b03_pre, b02_pre))
    axes[0, 0].set_title("Pra-kebakaran True Color RGB (2026-07-09)")
    axes[0, 1].imshow(stretch_composite(b04_post, b03_post, b02_post))
    axes[0, 1].set_title("Pasca-kebakaran True Color RGB (2026-10-02, Terlihat Kabut Asap)")
    axes[1, 0].imshow(stretch_composite(b12_pre, b08_pre, b04_pre))
    axes[1, 0].set_title("Pra-kebakaran SWIR False Color (B12-B08-B04)")
    axes[1, 1].imshow(stretch_composite(b12_post, b08_post, b04_post))
    axes[1, 1].set_title("Pasca-kebakaran SWIR False Color (B12-B08-B04 — Bekas Terbakar Merah/Cokelat)")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_comp = out_dir / "03_raw_pre_post_composites.png"
    plt.savefig(p_comp, dpi=150)
    plt.show() if show else plt.close(fig)

    return {"histograms": p_hist, "spectral_profile": p_prof, "raw_composites": p_comp}
