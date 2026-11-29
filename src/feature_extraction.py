"""Stage 5 — Feature Extraction: Shape, Spectral, and From-Scratch GLCM Haralick Texture Features."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import feature, measure

from . import ANALYSIS_RES_M, ATTRIBUTION, PIXEL_AREA_HA


def glcm_scratch(
    img_q: np.ndarray,
    levels: int = 16,
    distances: Tuple[int, ...] = (1,),
    angles_deg: Tuple[int, ...] = (0, 45, 90, 135),
) -> np.ndarray:
    """Core Algorithm #2 (From Scratch): Symmetric normalized GLCM (Haralick et al., 1973)."""
    H, W = img_q.shape
    offsets = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}
    P = np.zeros((levels, levels, len(distances), len(angles_deg)), dtype=np.float64)
    for di, d in enumerate(distances):
        for ai, ang in enumerate(angles_deg):
            dr, dc = offsets[ang]
            dr, dc = dr * d, dc * d
            r0, r1 = max(0, -dr), min(H, H - dr)
            c0, c1 = max(0, -dc), min(W, W - dc)
            src = img_q[r0:r1, c0:c1].ravel()
            dst = img_q[r0 + dr : r1 + dr, c0 + dc : c1 + dc].ravel()
            mat = np.zeros((levels, levels), dtype=np.float64)
            np.add.at(mat, (src, dst), 1.0)
            mat = mat + mat.T  # symmetric
            total = mat.sum()
            if total > 0:
                mat /= total
            P[:, :, di, ai] = mat
    return P


def glcm_props_scratch(P: np.ndarray) -> Dict[str, float]:
    """Compute Contrast, Dissimilarity, Homogeneity, Energy, and Correlation from GLCM tensor."""
    L = P.shape[0]
    i_idx, j_idx = np.ogrid[0:L, 0:L]
    diff = i_idx - j_idx
    abs_diff = np.abs(diff)

    contrast = np.sum(P * (diff[:, :, None, None] ** 2), axis=(0, 1))
    dissimilarity = np.sum(P * abs_diff[:, :, None, None], axis=(0, 1))
    homogeneity = np.sum(P / (1.0 + (diff[:, :, None, None] ** 2)), axis=(0, 1))
    energy = np.sqrt(np.sum(P ** 2, axis=(0, 1)))

    mu_i = np.sum(i_idx[:, :, None, None] * P, axis=(0, 1))
    mu_j = np.sum(j_idx[:, :, None, None] * P, axis=(0, 1))
    sig_i = np.sqrt(np.sum(((i_idx[:, :, None, None] - mu_i[None, None, :, :]) ** 2) * P, axis=(0, 1)))
    sig_j = np.sqrt(np.sum(((j_idx[:, :, None, None] - mu_j[None, None, :, :]) ** 2) * P, axis=(0, 1)))
    denom = sig_i * sig_j
    corr = np.where(
        denom > 1e-12,
        np.sum((i_idx[:, :, None, None] - mu_i[None, None, :, :]) * (j_idx[:, :, None, None] - mu_j[None, None, :, :]) * P, axis=(0, 1))
        / (denom + 1e-12),
        1.0,
    )
    return {
        "contrast": float(np.mean(contrast)),
        "dissimilarity": float(np.mean(dissimilarity)),
        "homogeneity": float(np.mean(homogeneity)),
        "energy": float(np.mean(energy)),
        "correlation": float(np.mean(corr)),
    }


def verify_glcm_implementation() -> pd.DataFrame:
    """Verify from-scratch GLCM & 5 Haralick properties against scikit-image on a 4x4 test matrix."""
    test_mat = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 2, 2, 2], [2, 2, 3, 3]], dtype=np.uint8)
    P_scr = glcm_scratch(test_mat, levels=4, distances=(1,), angles_deg=(0, 45, 90, 135))
    props_scr = glcm_props_scratch(P_scr)

    P_sk = feature.graycomatrix(
        test_mat,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=4,
        symmetric=True,
        normed=True,
    )
    rows = []
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        sk_val = float(np.mean(feature.graycoprops(P_sk, prop)))
        rows.append(
            {
                "property": prop,
                "scratch": round(props_scr[prop], 8),
                "skimage": round(sk_val, 8),
                "abs_diff": float(f"{abs(props_scr[prop] - sk_val):.2e}"),
            }
        )
    return pd.DataFrame(rows)


def extract_patch_features(
    lbl_mask: np.ndarray,
    prep: Dict,
    indices: Dict,
    save_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Extract Shape, Spectral, and GLCM Texture features per connected burned component."""
    post = prep["post"]
    # Quantize post-fire SWIR2 (B12) reflectance [0, 0.4] into 16 gray levels
    b12_q = np.clip((post["B12"] / 0.4) * 15.0, 0, 15).astype(np.uint8)

    rows: List[Dict] = []
    for reg in measure.regionprops(lbl_mask):
        pid = int(reg.label)
        pmask = lbl_mask == pid
        area_m2 = reg.area * (ANALYSIS_RES_M ** 2)
        area_ha = reg.area * PIXEL_AREA_HA
        perim_m = reg.perimeter * ANALYSIS_RES_M
        compactness = (4.0 * np.pi * area_m2) / (perim_m ** 2 + 1e-6)
        major_m = reg.axis_major_length * ANALYSIS_RES_M
        minor_m = reg.axis_minor_length * ANALYSIS_RES_M
        elongation = major_m / (minor_m + 1e-6)

        r0, c0, r1, c1 = reg.bbox
        sub_q = b12_q[r0:r1, c0:c1]
        glcm_p = glcm_props_scratch(glcm_scratch(sub_q, levels=16, distances=(1,), angles_deg=(0, 45, 90, 135)))

        rows.append(
            {
                "patch_id": pid,
                "pixels": int(reg.area),
                "area_ha": round(float(area_ha), 2),
                "perimeter_m": round(float(perim_m), 1),
                "compactness": round(float(compactness), 4),
                "eccentricity": round(float(reg.eccentricity), 4),
                "major_axis_m": round(float(major_m), 1),
                "minor_axis_m": round(float(minor_m), 1),
                "elongation": round(float(elongation), 3),
                "mean_nbr_pre": round(float(np.mean(indices["nbr_pre"][pmask])), 4),
                "mean_nbr_post": round(float(np.mean(indices["nbr_post"][pmask])), 4),
                "mean_dnbr": round(float(np.mean(indices["dnbr"][pmask])), 4),
                "mean_ndvi_pre": round(float(np.mean(indices["ndvi_pre"][pmask])), 4),
                "mean_ndvi_post": round(float(np.mean(indices["ndvi_post"][pmask])), 4),
                "mean_dndvi": round(float(np.mean(indices["dndvi"][pmask])), 4),
                "mean_b08_post": round(float(np.mean(post["B08"][pmask])), 4),
                "mean_b12_post": round(float(np.mean(post["B12"][pmask])), 4),
                "glcm_contrast": round(glcm_p["contrast"], 4),
                "glcm_dissimilarity": round(glcm_p["dissimilarity"], 4),
                "glcm_homogeneity": round(glcm_p["homogeneity"], 4),
                "glcm_energy": round(glcm_p["energy"], 4),
                "glcm_correlation": round(glcm_p["correlation"], 4),
            }
        )

    df = pd.DataFrame(rows).sort_values("area_ha", ascending=False).reset_index(drop=True)
    if save_csv is not None:
        save_csv = Path(save_csv)
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv, index=False)
    return df


def plot_feature_distributions(patch_df: pd.DataFrame, out_dir: str | Path, show: bool = True) -> Path:
    """Plot Stage 5 diagnostic distributions of patch area, compactness vs dNBR, and GLCM homogeneity."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].hist(np.log10(patch_df["area_ha"]), bins=25, color="firebrick", alpha=0.8, edgecolor="white")
    axes[0].set_title("Distribusi Luas Bercak (Skala log10 ha)")
    axes[0].set_xlabel("log10(Luas dalam ha)")
    axes[0].set_ylabel("Jumlah Bercak")

    sc = axes[1].scatter(
        patch_df["compactness"],
        patch_df["mean_dnbr"],
        c=np.log10(patch_df["area_ha"] + 1),
        cmap="YlOrRd",
        alpha=0.8,
        edgecolors="k",
        linewidths=0.4,
    )
    plt.colorbar(sc, ax=axes[1], label="log10(Luas ha + 1)")
    axes[1].set_title("Kekompakan Bentuk vs Rerata dNBR")
    axes[1].set_xlabel("Compactness (4πA / P²)")
    axes[1].set_ylabel("Mean dNBR Ternormalisasi")

    axes[2].scatter(patch_df["glcm_contrast"], patch_df["glcm_homogeneity"], color="steelblue", alpha=0.75, edgecolors="k", linewidths=0.4)
    axes[2].set_title("Tekstur GLCM Bercak: Kontras vs Homogenitas")
    axes[2].set_xlabel("GLCM Contrast (B12)")
    axes[2].set_ylabel("GLCM Homogeneity (B12)")

    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    save_path = out_dir / "01_patch_feature_distributions.png"
    plt.savefig(save_path, dpi=150)
    plt.show() if show else plt.close(fig)
    return save_path
