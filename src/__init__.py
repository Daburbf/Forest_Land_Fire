"""Modular Digital Image Processing (PCD) pipeline for Kalimantan 2026 Forest & Land Fire analysis."""

ATTRIBUTION = "Contains modified Copernicus Sentinel data 2026"
SEED = 42
ANALYSIS_RES_M = 20.0
PIXEL_AREA_HA = (ANALYSIS_RES_M ** 2) / 10000.0  # 0.04 ha per 20x20 m pixel
MIN_PATCH_PIXELS = 25  # 25 * 0.04 ha = 1.00 ha minimum mappable burn patch
REQUIRED_BANDS = [
    ("B02", 10),
    ("B03", 10),
    ("B04", 10),
    ("B08", 10),
    ("B11", 20),
    ("B12", 20),
    ("SCL", 20),
]
SCENES = ["pre_20260709", "post_20261002"]
