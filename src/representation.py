"""Stage 6 — Representation and Description: Contours, Freeman chain code, cartographic maps, and physical tables."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import ATTRIBUTION, PIXEL_AREA_HA
from .exploration import stretch_composite

FREEMAN_8_DIR = {
    (0, 1): 0,
    (-1, 1): 1,
    (-1, 0): 2,
    (-1, -1): 3,
    (0, -1): 4,
    (1, -1): 5,
    (1, 0): 6,
    (1, 1): 7,
}


def compute_freeman_chain_code(lbl_mask: np.ndarray, patch_id: int) -> Tuple[np.ndarray, List[int]]:
    """Extract external contour and Freeman 8-directional chain code (Freeman, 1961) for a patch."""
    mask_u8 = (lbl_mask == patch_id).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    main_cnt = max(contours, key=len)[:, 0, :]  # (N, 2) as (x, y)
    chain = []
    for i in range(len(main_cnt) - 1):
        dx = int(np.sign(main_cnt[i + 1, 0] - main_cnt[i, 0]))
        dy = int(np.sign(main_cnt[i + 1, 1] - main_cnt[i, 1]))
        if (dy, dx) in FREEMAN_8_DIR:
            chain.append(FREEMAN_8_DIR[(dy, dx)])
    return main_cnt, chain


def _plot_single_burned_map(
    post: Dict[str, np.ndarray],
    mask: np.ndarray,
    n_patches: int,
    tf20,
    title: str,
    overlay_rgba: Tuple[float, float, float, float],
    contour_color: str,
    save_path: Path,
    show: bool = True,
) -> Path:
    """Render a publication-grade cartographic burned-area map with contours, scale bar, north arrow, and CRS."""
    H, W = mask.shape
    extent = [tf20.c, tf20.c + W * 20.0, tf20.f + H * (-20.0), tf20.f]

    fig, ax = plt.subplots(figsize=(9.5, 9.2))
    ax.imshow(stretch_composite(post["B12"], post["B08"], post["B04"]), extent=extent)

    overlay = np.zeros((H, W, 4), dtype=np.float32)
    overlay[mask] = list(overlay_rgba)
    ax.imshow(overlay, extent=extent)

    # Overlay crisp external contours in UTM coordinates
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        if len(cnt) >= 4:
            xs = tf20.c + (cnt[:, 0, 0] + 0.5) * 20.0
            ys = tf20.f - (cnt[:, 0, 1] + 0.5) * 20.0
            ax.plot(xs, ys, color=contour_color, linewidth=0.65, alpha=0.85)

    # 5 km scale bar
    sb_x0, sb_y0 = extent[0] + 1000, extent[2] + 950
    ax.plot([sb_x0, sb_x0 + 5000], [sb_y0, sb_y0], color="white", linewidth=4.2)
    ax.text(sb_x0 + 2500, sb_y0 + 380, "5 km", color="white", ha="center", fontweight="bold", fontsize=10)

    # North arrow
    na_x, na_y = extent[1] - 1100, extent[2] + 950
    ax.annotate(
        "U",
        xy=(na_x, na_y + 1350),
        xytext=(na_x, na_y),
        arrowprops=dict(facecolor="white", edgecolor="black", width=3.5, headwidth=11),
        ha="center",
        va="top",
        color="white",
        fontsize=12,
        fontweight="bold",
    )

    area_ha = float(mask.sum() * PIXEL_AREA_HA)
    leg_patch = mpatches.Patch(
        facecolor=overlay_rgba[:3],
        alpha=0.75,
        edgecolor=contour_color,
        label=f"Area Terbakar ({area_ha:,.2f} ha | {n_patches} bercak)",
    )
    ax.legend(handles=[leg_patch], loc="upper right", framealpha=0.9, fontsize=9.5)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Easting (m, EPSG:32749 / UTM 49S)")
    ax.set_ylabel("Northing (m, EPSG:32749 / UTM 49S)")
    ax.grid(True, linestyle=":", alpha=0.35, color="white")
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(save_path, dpi=180)
    plt.show() if show else plt.close(fig)
    return save_path


def generate_representation_maps(
    prep: Dict,
    seg: Dict,
    patch_df: pd.DataFrame,
    out_dir: str | Path,
    show: bool = True,
) -> Dict[str, Path]:
    """Generate Stage 6 separate maps for Otsu, Adaptive, Connected Components, and Largest Patch Contour."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    post, tf20 = prep["post"], prep["transform"]

    p_otsu = _plot_single_burned_map(
        post,
        seg["mask_otsu_final"],
        seg["n_otsu"],
        tf20,
        "Peta Area Terbakar — Metode A: Ambang Otsu (Jul–Okt 2026, Kec. Matan Hilir Selatan)",
        (1.0, 0.15, 0.05, 0.50),
        "yellow",
        out_dir / "01_burned_area_map_otsu.png",
        show=show,
    )

    p_adapt = _plot_single_burned_map(
        post,
        seg["mask_adapt_final"],
        seg["n_adapt"],
        tf20,
        "Peta Area Terbakar — Metode B: Ambang Adaptif Lokal (Jul–Okt 2026, Kec. Matan Hilir Selatan)",
        (1.0, 0.55, 0.0, 0.55),
        "cyan",
        out_dir / "02_burned_area_map_adaptive.png",
        show=show,
    )

    # Connected-component visualization (Otsu)
    H, W = seg["lbl_otsu"].shape
    extent = [tf20.c, tf20.c + W * 20.0, tf20.f + H * (-20.0), tf20.f]
    fig, ax = plt.subplots(figsize=(9.2, 8.8))
    cmap_cc = plt.get_cmap("tab20", max(2, seg["n_otsu"]))
    lbl_vis = np.ma.masked_where(seg["lbl_otsu"] == 0, seg["lbl_otsu"])
    ax.imshow(stretch_composite(post["B04"], post["B03"], post["B02"]), extent=extent, alpha=0.45)
    ax.imshow(lbl_vis, cmap=cmap_cc, interpolation="nearest", extent=extent)
    ax.set_title(f"Visualisasi Pelabelan Komponen Terhubung — Otsu (n = {seg['n_otsu']} bercak >= 1,0 ha)", fontweight="bold")
    ax.set_xlabel("Easting (m, EPSG:32749)")
    ax.set_ylabel("Northing (m, EPSG:32749)")
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=9, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_cc = out_dir / "03_connected_components_map.png"
    plt.savefig(p_cc, dpi=160)
    plt.show() if show else plt.close(fig)

    # Contour + Freeman chain code direction histogram for largest patch
    largest_id = int(patch_df.iloc[0]["patch_id"])
    largest_ha = float(patch_df.iloc[0]["area_ha"])
    main_cnt, chain_code = compute_freeman_chain_code(seg["lbl_otsu"], largest_id)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].imshow(seg["lbl_otsu"] == largest_id, cmap="gray")
    axes[0].plot(main_cnt[:, 0], main_cnt[:, 1], color="crimson", linewidth=1.3, label="Kontur Eksternal")
    axes[0].set_title(f"Kontur Bercak Terbesar (ID={largest_id}, {largest_ha:,.2f} ha)")
    axes[0].legend()
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    dir_counts = np.bincount(chain_code, minlength=8)
    axes[1].bar(range(8), dir_counts, color="steelblue", edgecolor="black")
    axes[1].set_xticks(range(8))
    axes[1].set_xticklabels(["0 (T)", "1 (TL)", "2 (U)", "3 (BL)", "4 (B)", "5 (BD)", "6 (S)", "7 (TG)"])
    axes[1].set_title(f"Distribusi Kode Rantai Freeman 8-Arah (Total {len(chain_code):,} langkah)")
    axes[1].set_xlabel("Kode Arah Freeman")
    axes[1].set_ylabel("Frekuensi Langkah")
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_chain = out_dir / "04_contour_freeman_chain_code.png"
    plt.savefig(p_chain, dpi=150)
    plt.show() if show else plt.close(fig)

    return {
        "otsu_map": p_otsu,
        "adaptive_map": p_adapt,
        "connected_components": p_cc,
        "freeman_contour": p_chain,
        "largest_patch_id": largest_id,
        "chain_code_len": len(chain_code),
        "chain_code_preview": chain_code[:30],
    }
