"""Stage 4 — Image Processing and Segmentation: Spectral indices, Otsu (from scratch), Adaptive, Morphology, CCL."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import filters, morphology

from . import ATTRIBUTION, MIN_PATCH_PIXELS, PIXEL_AREA_HA, SEED


def compute_spectral_indices(prep: Dict) -> Dict[str, np.ndarray | float]:
    """Compute NBR, raw dNBR, PIF-normalized dNBR (Key & Benson, 2006), NDVI, and dNDVI."""
    pre, post = prep["pre"], prep["post"]
    eps = 1e-6

    nbr_pre = (pre["B08"] - pre["B12"]) / (pre["B08"] + pre["B12"] + eps)
    nbr_post = (post["B08"] - post["B12"]) / (post["B08"] + post["B12"] + eps)
    dnbr_raw = nbr_pre - nbr_post

    # Unsupervised temporal normalization using invariant vegetation (SCL=4 in both dates)
    dnbr_offset = float(np.median(dnbr_raw[prep["pif_veg_mask"]]))
    dnbr = dnbr_raw - dnbr_offset

    ndvi_pre = (pre["B08"] - pre["B04"]) / (pre["B08"] + pre["B04"] + eps)
    ndvi_post = (post["B08"] - post["B04"]) / (post["B08"] + post["B04"] + eps)
    dndvi = ndvi_pre - ndvi_post

    return {
        "nbr_pre": nbr_pre,
        "nbr_post": nbr_post,
        "dnbr_raw": dnbr_raw,
        "dnbr_offset": dnbr_offset,
        "dnbr": dnbr,
        "ndvi_pre": ndvi_pre,
        "ndvi_post": ndvi_post,
        "dndvi": dndvi,
    }


def otsu_threshold_scratch(values: np.ndarray, nbins: int = 256) -> Tuple[float, np.ndarray, np.ndarray]:
    """Core Algorithm #1 (From Scratch): Otsu (1979) between-class variance maximization.

    Maximizes:
        sigma_B^2(t) = w0(t) * w1(t) * [mu0(t) - mu1(t)]^2
    """
    vmin, vmax = float(np.min(values)), float(np.max(values))
    hist, bin_edges = np.histogram(values, bins=nbins, range=(vmin, vmax))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    prob = hist.astype(np.float64) / hist.sum()

    w0 = np.cumsum(prob)
    w1 = 1.0 - w0
    mu_cum = np.cumsum(prob * bin_centers)
    mu_total = mu_cum[-1]

    valid = (w0 > 0) & (w1 > 0)
    mu0 = np.zeros_like(w0)
    mu1 = np.zeros_like(w1)
    mu0[valid] = mu_cum[valid] / w0[valid]
    mu1[valid] = (mu_total - mu_cum[valid]) / w1[valid]

    sigma_b2 = np.zeros_like(w0)
    sigma_b2[valid] = w0[valid] * w1[valid] * (mu0[valid] - mu1[valid]) ** 2
    best_idx = int(np.argmax(sigma_b2))
    return float(bin_centers[best_idx]), bin_centers, sigma_b2


def verify_otsu_implementation(dnbr_vals: np.ndarray) -> Dict[str, float]:
    """Verify from-scratch Otsu against synthetic bimodal data, skimage, and OpenCV."""
    rng = np.random.default_rng(SEED)
    synth = np.concatenate([rng.normal(0.1, 0.05, 5000), rng.normal(0.7, 0.05, 5000)])
    t_synth_scr, _, _ = otsu_threshold_scratch(synth, nbins=256)
    t_synth_sk = float(filters.threshold_otsu(synth, nbins=256))

    t_scr, _, _ = otsu_threshold_scratch(dnbr_vals, nbins=256)
    t_sk = float(filters.threshold_otsu(dnbr_vals, nbins=256))

    vmin, vmax = float(dnbr_vals.min()), float(dnbr_vals.max())
    u8 = np.round((dnbr_vals - vmin) / (vmax - vmin + 1e-9) * 255).astype(np.uint8)
    t_cv_u8, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_cv = vmin + (t_cv_u8 / 255.0) * (vmax - vmin)

    return {
        "synthetic_scratch": round(t_synth_scr, 5),
        "synthetic_skimage": round(t_synth_sk, 5),
        "synthetic_diff": round(abs(t_synth_scr - t_synth_sk), 6),
        "dnbr_scratch": round(t_scr, 4),
        "dnbr_skimage": round(t_sk, 4),
        "dnbr_opencv_8bit": round(t_cv, 4),
        "dnbr_diff_skimage": round(abs(t_scr - t_sk), 6),
    }


def adaptive_burn_mask(
    dnbr_arr: np.ndarray,
    nbr_post_arr: np.ndarray,
    valid_mask: np.ndarray,
    sigma_px: int = 25,
    offset_c: float = 0.05,
    floor_dnbr: float = 0.15,
    max_nbr_post: float = 0.30,
) -> np.ndarray:
    """Method B: Normalized Gaussian local adaptive thresholding with physical burn-signal constraints."""
    dnbr_f = np.where(valid_mask, np.clip(dnbr_arr, -0.5, 1.2), 0.0).astype(np.float32)
    num = ndimage.gaussian_filter(np.where(valid_mask, dnbr_f, 0.0), sigma=sigma_px)
    den = ndimage.gaussian_filter(valid_mask.astype(np.float32), sigma=sigma_px) + 1e-6
    local_mean = num / den
    return (
        valid_mask
        & (dnbr_f > (local_mean + offset_c))
        & (dnbr_f > floor_dnbr)
        & (nbr_post_arr < max_nbr_post)
    )


def clean_morphology(raw_mask: np.ndarray, valid_land: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply morphological Opening (remove 1-2 px speckles) followed by Closing (fill pinholes)."""
    kernel = np.ones((kernel_size, kernel_size), dtype=bool)
    opened = morphology.binary_opening(raw_mask, footprint=kernel)
    closed = morphology.binary_closing(opened, footprint=kernel)
    return closed & valid_land


def filter_and_label_patches(binary_mask: np.ndarray, min_px: int = MIN_PATCH_PIXELS):
    """8-connected component labeling and minimum mappable patch filtering (>= 1.0 ha)."""
    struct = np.ones((3, 3), dtype=int)
    lbl_raw, n_raw = ndimage.label(binary_mask, structure=struct)
    counts = np.bincount(lbl_raw.ravel())
    keep = counts >= min_px
    keep[0] = False
    clean_mask = keep[lbl_raw]
    lbl_clean, n_clean = ndimage.label(clean_mask, structure=struct)
    return lbl_clean, int(n_clean), int(n_raw), clean_mask


def run_segmentation_pipeline(prep: Dict, indices: Dict) -> Dict:
    """Run Method A (Otsu), Method B (Adaptive), sensitivity tests, morphology, and CCL."""
    valid_land = prep["valid_land"]
    dnbr = indices["dnbr"]
    nbr_post = indices["nbr_post"]

    dnbr_vals = np.clip(dnbr[valid_land], -0.5, 1.2)
    otsu_verif = verify_otsu_implementation(dnbr_vals)
    t_otsu, bins_c, sigma_b2 = otsu_threshold_scratch(dnbr_vals, nbins=256)

    # Method A: Otsu
    mask_otsu_raw = valid_land & (dnbr > t_otsu)
    mask_otsu_morph = clean_morphology(mask_otsu_raw, valid_land, kernel_size=3)
    lbl_otsu, n_otsu, n_otsu_raw, mask_otsu_final = filter_and_label_patches(mask_otsu_morph)

    # Method B: Adaptive Local Gaussian
    mask_adapt_raw = adaptive_burn_mask(dnbr, nbr_post, valid_land, sigma_px=25, offset_c=0.05, floor_dnbr=0.15, max_nbr_post=0.30)
    mask_adapt_morph = clean_morphology(mask_adapt_raw, valid_land, kernel_size=3)
    lbl_adapt, n_adapt, n_adapt_raw, mask_adapt_final = filter_and_label_patches(mask_adapt_morph)

    # Parameter sensitivity analysis for Adaptive
    sens_rows = []
    for sig in [15, 25, 40]:
        for c_off in [0.02, 0.05, 0.08]:
            m = adaptive_burn_mask(dnbr, nbr_post, valid_land, sigma_px=sig, offset_c=c_off)
            sens_rows.append({"sigma_px": sig, "offset_C": c_off, "raw_burned_ha": round(float(m.sum() * PIXEL_AREA_HA), 2)})
    sens_df = pd.DataFrame(sens_rows)

    # Agreement between Otsu and Adaptive (final masks)
    inter = int(np.sum(mask_otsu_final & mask_adapt_final))
    union = int(np.sum(mask_otsu_final | mask_adapt_final))
    agreement_iou = inter / (union + 1e-6)

    return {
        "t_otsu": t_otsu,
        "bins_c": bins_c,
        "sigma_b2": sigma_b2,
        "otsu_verification": otsu_verif,
        "mask_otsu_raw": mask_otsu_raw,
        "mask_otsu_morph": mask_otsu_morph,
        "mask_otsu_final": mask_otsu_final,
        "lbl_otsu": lbl_otsu,
        "n_otsu_raw": n_otsu_raw,
        "n_otsu": n_otsu,
        "mask_adapt_raw": mask_adapt_raw,
        "mask_adapt_morph": mask_adapt_morph,
        "mask_adapt_final": mask_adapt_final,
        "lbl_adapt": lbl_adapt,
        "n_adapt_raw": n_adapt_raw,
        "n_adapt": n_adapt,
        "sensitivity_df": sens_df,
        "agreement_iou": round(float(agreement_iou), 4),
    }


def plot_segmentation_outputs(
    prep: Dict,
    indices: Dict,
    seg: Dict,
    out_dir: str | Path,
    show: bool = True,
) -> Dict[str, Path]:
    """Generate Stage 4 figures: NBR/dNBR distributions + Otsu curve, spatial NBR/dNBR maps, and Otsu vs Adaptive comparison."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_land = prep["valid_land"]

    # 1. NBR & normalized dNBR distributions + Otsu between-class variance curve
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    axes[0].hist(indices["nbr_pre"][valid_land], bins=80, alpha=0.6, density=True, label="NBR Pra-kebakaran", color="seagreen")
    axes[0].hist(indices["nbr_post"][valid_land], bins=80, alpha=0.6, density=True, label="NBR Pasca-kebakaran", color="firebrick")
    axes[0].set_title("Distribusi Indeks NBR (Lahan Valid)")
    axes[0].set_xlabel("NBR")
    axes[0].set_ylabel("Kepadatan")
    axes[0].legend()

    axes[1].hist(np.clip(indices["dnbr"][valid_land], -0.5, 1.2), bins=80, color="darkorange", alpha=0.75, density=True, label="dNBR Ternormalisasi")
    axes[1].axvline(seg["t_otsu"], color="navy", linestyle="--", linewidth=2, label=f"Ambang Otsu = {seg['t_otsu']:.4f}")
    ax2 = axes[1].twinx()
    ax2.plot(seg["bins_c"], seg["sigma_b2"], color="black", linewidth=1.6, alpha=0.8, label=r"$\sigma_B^2(t)$")
    ax2.set_ylabel("Varians Antar-Kelas $\\sigma_B^2(t)$", fontsize=9)
    axes[1].set_title(f"Distribusi dNBR (Offset PIF = {indices['dnbr_offset']:.4f}) & Kurva Otsu")
    axes[1].set_xlabel("dNBR Ternormalisasi")
    axes[1].set_ylabel("Kepadatan")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_dist = out_dir / "01_nbr_dnbr_otsu_curve.png"
    plt.savefig(p_dist, dpi=150)
    plt.show() if show else plt.close(fig)

    # 2. Spatial NBR & dNBR maps
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im0 = axes[0].imshow(np.where(valid_land, indices["nbr_pre"], np.nan), cmap="RdYlGn", vmin=-0.4, vmax=0.85)
    axes[0].set_title("NBR Pra-kebakaran (2026-07-09)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(np.where(valid_land, indices["nbr_post"], np.nan), cmap="RdYlGn", vmin=-0.4, vmax=0.85)
    axes[1].set_title("NBR Pasca-kebakaran (2026-10-02)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(np.where(valid_land, indices["dnbr"], np.nan), cmap="RdYlGn_r", vmin=-0.2, vmax=0.7)
    axes[2].set_title(f"dNBR Ternormalisasi (Offset={indices['dnbr_offset']:.4f})")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_maps = out_dir / "02_nbr_dnbr_spatial_maps.png"
    plt.savefig(p_maps, dpi=150)
    plt.show() if show else plt.close(fig)

    # 3. Otsu raw vs Otsu morph+CCL vs Adaptive morph+CCL
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5))
    axes[0].imshow(seg["mask_otsu_raw"], cmap="gray")
    axes[0].set_title(f"Otsu Mentah\n({seg['mask_otsu_raw'].sum()*PIXEL_AREA_HA:,.1f} ha)")
    axes[1].imshow(seg["mask_otsu_final"], cmap="gray")
    axes[1].set_title(f"Otsu + Morfologi + CCL >=1 ha\n({seg['mask_otsu_final'].sum()*PIXEL_AREA_HA:,.1f} ha | {seg['n_otsu']} bercak)")
    axes[2].imshow(seg["mask_adapt_final"], cmap="gray")
    axes[2].set_title(f"Adaptif Lokal + Morfologi + CCL >=1 ha\n({seg['mask_adapt_final'].sum()*PIXEL_AREA_HA:,.1f} ha | {seg['n_adapt']} bercak)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_comp = out_dir / "03_segmentation_morphology_comparison.png"
    plt.savefig(p_comp, dpi=150)
    plt.show() if show else plt.close(fig)

    return {"distributions": p_dist, "nbr_dnbr_maps": p_maps, "comparison": p_comp}
