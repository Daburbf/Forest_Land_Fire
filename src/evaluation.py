"""Stage 7 (Accuracy Evaluation & Error Analysis) and Stage 8 (Optional Random Forest ML Bonus)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from . import ATTRIBUTION, PIXEL_AREA_HA, SEED
from .exploration import stretch_composite
from .segmentation import clean_morphology, filter_and_label_patches


def _metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    return {
        "Method": name,
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "IoU_Burned": round(float(jaccard_score(y_true, y_pred, zero_division=0)), 4),
    }


def evaluate_stage7_segmentation(
    ref_df: pd.DataFrame,
    prep: Dict,
    seg: Dict,
    out_dir: str | Path,
    show: bool = True,
) -> Dict:
    """Stage 7: Evaluate Otsu & Adaptive on all 158 visually interpreted reference points + error case zoom."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre, post = prep["pre"], prep["post"]

    rows = ref_df["row_20m"].values
    cols = ref_df["col_20m"].values
    y_true = ref_df["label"].values

    y_otsu = seg["mask_otsu_final"][rows, cols].astype(int)
    y_adapt = seg["mask_adapt_final"][rows, cols].astype(int)

    eval_all_df = pd.DataFrame(
        [
            _metric_row("Otsu (Semua 158 Sampel)", y_true, y_otsu),
            _metric_row("Adaptif Lokal (Semua 158 Sampel)", y_true, y_adapt),
        ]
    )
    eval_all_df.to_csv(out_dir / "stage7_segmentation_metrics_all158.csv", index=False)

    # 1. Reference samples & 4x4 spatial blocks map
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    ax.imshow(stretch_composite(post["B12"], post["B08"], post["B04"]))
    burned_ref = ref_df[ref_df["label"] == 1]
    unburned_ref = ref_df[ref_df["label"] == 0]
    ax.scatter(burned_ref["col_20m"], burned_ref["row_20m"], c="yellow", edgecolors="black", s=38, label=f"Terbakar (n={len(burned_ref)})")
    ax.scatter(unburned_ref["col_20m"], unburned_ref["row_20m"], c="cyan", edgecolors="black", s=38, label=f"Tidak Terbakar (n={len(unburned_ref)})")
    for k in range(1, 4):
        ax.axhline(k * (886 // 4), color="white", linestyle="--", alpha=0.6)
        ax.axvline(k * (891 // 4), color="white", linestyle="--", alpha=0.6)
    ax.set_title("Distribusi 158 Sampel Referensi & Grid Blok Spasial 4×4", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_ref = out_dir / "01_reference_samples_spatial_blocks.png"
    plt.savefig(p_ref, dpi=150)
    plt.show() if show else plt.close(fig)

    # 2. Confusion matrices for Otsu vs Adaptive on all 158 samples
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, (title, yp) in zip(axes, [("Otsu (n=158)", y_otsu), ("Adaptif Lokal (n=158)", y_adapt)]):
        cm = confusion_matrix(y_true, yp)
        ConfusionMatrixDisplay(cm, display_labels=["Tidak Terbakar", "Terbakar"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(title)
    plt.tight_layout()
    p_cm = out_dir / "02_stage7_confusion_matrices.png"
    plt.savefig(p_cm, dpi=150)
    plt.show() if show else plt.close(fig)

    # 3. Specific failed segmentation case zoom (Northern sector cleared land / haze false positives)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    r0, r1, c0, c1 = 100, 350, 450, 750
    axes[0].imshow(stretch_composite(pre["B12"][r0:r1, c0:c1], pre["B08"][r0:r1, c0:c1], pre["B04"][r0:r1, c0:c1]))
    axes[0].set_title("Pra-kebakaran SWIR (Sektor Utara)")
    axes[1].imshow(stretch_composite(post["B12"][r0:r1, c0:c1], post["B08"][r0:r1, c0:c1], post["B04"][r0:r1, c0:c1]))
    axes[1].set_title("Pasca-kebakaran SWIR (Lahan Terbuka & Kabut)")
    axes[2].imshow(seg["mask_otsu_final"][r0:r1, c0:c1], cmap="Reds")
    axes[2].set_title("Deteksi Otsu (Termasuk False Positive Tepi)")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.5, 0.01, ATTRIBUTION, ha="center", fontsize=8.5, color="dimgray")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p_err = out_dir / "03_error_case_zoom.png"
    plt.savefig(p_err, dpi=150)
    plt.show() if show else plt.close(fig)

    # Count FP / FN breakdown by landcover_type for Otsu
    err_df = ref_df.copy()
    err_df["pred_otsu"] = y_otsu
    err_df["pred_adapt"] = y_adapt
    err_breakdown = err_df.groupby(["landcover_type", "label"])[["pred_otsu", "pred_adapt"]].mean().reset_index()

    return {
        "metrics_all158": eval_all_df,
        "error_breakdown": err_breakdown,
        "ref_map": p_ref,
        "cm_plot": p_cm,
        "error_zoom": p_err,
    }


def run_optional_ml_bonus(
    ref_df: pd.DataFrame,
    prep: Dict,
    indices: Dict,
    seg: Dict,
    aoi_area_ha: float,
    out_dir: str | Path,
    model_path: str | Path,
    show: bool = True,
) -> Dict:
    """Stage 8 (Optional Bonus): Random Forest with 4x4 Spatial-Block CV & held-out block comparison."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    post, valid_land = prep["post"], prep["valid_land"]
    dnbr = indices["dnbr"]

    # Local texture (5x5 std) computed quickly via uniform_filter identity: sqrt(E[X^2] - E[X]^2)
    def fast_local_std(arr: np.ndarray, size: int = 5) -> np.ndarray:
        a = arr.astype(np.float64)
        mean = ndimage.uniform_filter(a, size=size)
        mean_sq = ndimage.uniform_filter(a * a, size=size)
        return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)

    dnbr_local_std = fast_local_std(np.where(valid_land, dnbr, 0.0), size=5)
    b12_local_std = fast_local_std(post["B12"], size=5)

    feature_names = [
        "B02_post", "B03_post", "B04_post", "B08_post", "B11_post", "B12_post",
        "NBR_pre", "NBR_post", "dNBR", "NDVI_pre", "NDVI_post", "dNDVI",
        "dNBR_local_std5", "B12_local_std5",
    ]
    feature_stack = np.stack(
        [
            post["B02"], post["B03"], post["B04"], post["B08"], post["B11"], post["B12"],
            indices["nbr_pre"], indices["nbr_post"], dnbr,
            indices["ndvi_pre"], indices["ndvi_post"], indices["dndvi"],
            dnbr_local_std, b12_local_std,
        ],
        axis=-1,
    )

    rows = ref_df["row_20m"].values
    cols = ref_df["col_20m"].values
    X = feature_stack[rows, cols, :]
    y = ref_df["label"].values
    groups = ref_df["spatial_block"].values

    # Spatial-block train/test split (prevents spatial data leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train, g_test = groups[train_idx], groups[test_idx]

    cv = StratifiedGroupKFold(n_splits=4)
    best_score, best_params = -1.0, {}
    for md_val in [6, 12, None]:
        for msl in [1, 3, 5]:
            scores = []
            for tr, va in cv.split(X_train, y_train, g_train):
                clf = RandomForestClassifier(
                    n_estimators=300,
                    max_depth=md_val,
                    min_samples_leaf=msl,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                )
                clf.fit(X_train[tr], y_train[tr])
                scores.append(f1_score(y_train[va], clf.predict(X_train[va])))
            mean_f1 = float(np.mean(scores))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = {"max_depth": md_val, "min_samples_leaf": msl}

    rf_model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
        **best_params,
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf_test = rf_model.predict(X_test)

    # Fair side-by-side evaluation on the EXACT same held-out spatial test blocks
    test_rows, test_cols = rows[test_idx], cols[test_idx]
    y_pred_otsu_test = seg["mask_otsu_final"][test_rows, test_cols].astype(int)
    y_pred_adapt_test = seg["mask_adapt_final"][test_rows, test_cols].astype(int)

    eval_test_df = pd.DataFrame(
        [
            _metric_row("Otsu (Blok Uji)", y_test, y_pred_otsu_test),
            _metric_row("Adaptif Lokal (Blok Uji)", y_test, y_pred_adapt_test),
            _metric_row("Random Forest (Blok Uji)", y_test, y_pred_rf_test),
        ]
    )
    eval_test_df.to_csv(out_dir / "stage8_model_comparison_test_blocks.csv", index=False)

    # Confusion matrices (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    for ax, (mname, yp) in zip(
        axes,
        [("Otsu", y_pred_otsu_test), ("Adaptif Lokal", y_pred_adapt_test), ("Random Forest (Bonus)", y_pred_rf_test)],
    ):
        cm = confusion_matrix(y_test, yp)
        ConfusionMatrixDisplay(cm, display_labels=["Tidak Terbakar", "Terbakar"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{mname} (n={len(y_test)})")
    plt.tight_layout()
    p_cm3 = out_dir / "04_bonus_ml_confusion_matrices.png"
    plt.savefig(p_cm3, dpi=150)
    plt.show() if show else plt.close(fig)

    # Feature importance
    imp_df = pd.DataFrame({"feature": feature_names, "importance": rf_model.feature_importances_}).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.2, 5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="steelblue")
    ax.set_title("Random Forest Feature Importance (Gini)")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    p_imp = out_dir / "05_rf_feature_importance.png"
    plt.savefig(p_imp, dpi=150)
    plt.show() if show else plt.close(fig)

    # Full-AOI RF prediction + morphology + >= 1.0 ha CCL
    X_all = feature_stack[valid_land]
    rf_pred_full = np.zeros(valid_land.shape, dtype=bool)
    rf_pred_full[valid_land] = rf_model.predict(X_all).astype(bool)
    rf_pred_clean = clean_morphology(rf_pred_full, valid_land, kernel_size=3)
    lbl_rf, n_rf, _, mask_rf_final = filter_and_label_patches(rf_pred_clean)

    # Save trained model
    with open(model_path, "wb") as f:
        pickle.dump({"model": rf_model, "features": feature_names, "best_params": best_params}, f)

    # Burned area summary table across all 3 methods
    summary_df = pd.DataFrame(
        [
            {
                "Method": "Otsu (Utama)",
                "Burned_Area_ha": round(float(seg["mask_otsu_final"].sum() * PIXEL_AREA_HA), 2),
                "AOI_Percent": round(float(seg["mask_otsu_final"].sum() * PIXEL_AREA_HA / aoi_area_ha * 100.0), 2),
                "Num_Patches": int(seg["n_otsu"]),
            },
            {
                "Method": "Adaptif Lokal (Pembanding)",
                "Burned_Area_ha": round(float(seg["mask_adapt_final"].sum() * PIXEL_AREA_HA), 2),
                "AOI_Percent": round(float(seg["mask_adapt_final"].sum() * PIXEL_AREA_HA / aoi_area_ha * 100.0), 2),
                "Num_Patches": int(seg["n_adapt"]),
            },
            {
                "Method": "Random Forest (Bonus ML)",
                "Burned_Area_ha": round(float(mask_rf_final.sum() * PIXEL_AREA_HA), 2),
                "AOI_Percent": round(float(mask_rf_final.sum() * PIXEL_AREA_HA / aoi_area_ha * 100.0), 2),
                "Num_Patches": int(n_rf),
            },
        ]
    )
    summary_df.to_csv(out_dir / "burned_area_summary_all_methods.csv", index=False)

    return {
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "train_blocks": sorted(set(g_train.tolist())),
        "test_blocks": sorted(set(g_test.tolist())),
        "best_cv_f1": round(best_score, 4),
        "best_params": best_params,
        "metrics_test_blocks": eval_test_df,
        "summary_df": summary_df,
        "mask_rf_final": mask_rf_final,
        "n_rf": int(n_rf),
        "cm_plot": p_cm3,
        "imp_plot": p_imp,
        "model_path": model_path,
    }
