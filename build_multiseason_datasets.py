"""
Unified Multi-Season Tier 2 (`pixel_level`) & Tier 3 (`5_band`) Dataset Builder
for all 14 active 2025–2026 fields across 5 consecutive historical seasons each
(70 field-seasons total: 2020–2024 for 2025 fields; 2021–2025 for 2026 fields).

Design & Scientific Integrity Guarantees:
- 100% schema & formula parity with `datasets/2025/` and `datasets/2026/`:
  - Tier 2 (`datasets/multiseason/{year}/pixel_level/{short_name}_pixel_features.csv`):
    Exact 22 columns (`image, Pixel_ID, Point_ID, Aleket_cnt, lat, long,
    distance_from_border, date, Days_Before_Sample, ndvi, ndvi_std, gndvi,
    green_red_ratio, ndre, green, entropy_5x5, entropy_15x15, homogeneity_5x5,
    homogeneity_15x15, asm_5x5, relative_spatial_ndvi, relative_temporal_ndvi`).
  - Tier 3 (`datasets/multiseason/{year}/5_band/{short_name}_pixel_5bands.csv`):
    Exact 24 columns (`image, Pixel_ID, Point_ID, Aleket_cnt, lat, long,
    distance_from_border, date, Days_Before_Sample, blue, green, red, red_edge,
    nir, blue_norm, blue_p95_norm, green_norm, green_p95_norm, red_norm,
    red_p95_norm, red_edge_norm, red_edge_p95_norm, nir_norm, nir_p95_norm`).
- Unlabeled historical seasons: `Point_ID = NaN` and `Aleket_cnt = NaN` for every
  row (matching the exact unlabeled-pixel convention of `datasets/2025/` and `2026/`).
- Strict Formula Integrity:
  - 8-band SuperDove SR (`src.count == 8`): Blue=1, Green=3, Red=5, RedEdge=6, NIR=7.
  - 4-band Dove/Dove-R SR (`src.count == 4`, in 2020): Blue=0, Green=1, Red=2, NIR=3;
    `red_edge`, `red_edge_norm`, `red_edge_p95_norm`, and `ndre` are strictly `NaN`
    (NEVER substituting Red for Red Edge).
- Cloud & Quality Masking:
  - Enforces field-level UDM2 clear coverage `>= 80.0%` (`UDM_CLEAR_THRESHOLD`).
  - Masks individual pixels flagged non-clear in UDM2 (`clear == 0`) to `NaN`.
- Cross-Season Pixel Co-Registration:
  - Defines ONE canonical 3.0m UTM Zone 36N (`EPSG:32636`) master pixel grid per
    field inside its exact boundary polygon so `Pixel_ID`, `(lat, long)`, and
    `distance_from_border` are 1-to-1 identical across all 5 seasons AND across
    both Tier 2 and Tier 3.
"""

from __future__ import annotations

import concurrent.futures
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.mask
import rasterio.transform
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
import shapely
from shapely.geometry.base import BaseGeometry

warnings.filterwarnings("ignore")

# Deterministic seed for scientific reproducibility
np.random.seed(42)

# Constants
METRIC_EPSG: int = 32636
WGS84_EPSG: int = 4326
UDM_CLEAR_THRESHOLD: float = 80.0
RAW_BANDS: Tuple[str, ...] = ("blue", "green", "red", "red_edge", "nir")

TIER2_COLUMNS: List[str] = [
    "image",
    "Pixel_ID",
    "Point_ID",
    "Aleket_cnt",
    "lat",
    "long",
    "distance_from_border",
    "date",
    "Days_Before_Sample",
    "ndvi",
    "ndvi_std",
    "gndvi",
    "green_red_ratio",
    "ndre",
    "green",
    "entropy_5x5",
    "entropy_15x15",
    "homogeneity_5x5",
    "homogeneity_15x15",
    "asm_5x5",
    "relative_spatial_ndvi",
    "relative_temporal_ndvi",
]

TIER3_COLUMNS: List[str] = [
    "image",
    "Pixel_ID",
    "Point_ID",
    "Aleket_cnt",
    "lat",
    "long",
    "distance_from_border",
    "date",
    "Days_Before_Sample",
    "blue",
    "green",
    "red",
    "red_edge",
    "nir",
    "blue_norm",
    "blue_p95_norm",
    "green_norm",
    "green_p95_norm",
    "red_norm",
    "red_p95_norm",
    "red_edge_norm",
    "red_edge_p95_norm",
    "nir_norm",
    "nir_p95_norm",
]

# Canonical short names matching datasets/2025/ and datasets/2026/ filenames
FIELD_SHORT_NAME_MAP: Dict[str, str] = {
    "Monitor_GDD714_Broomrape_2025-06-05": "Havat_gadash_25",
    "Broomrape_Sampling_Gonen_2025-06-30": "Gonen_2025",
    "Havat_mataim_7.7.2025": "Havat_mataim_7.7.2025",
    "rimonim_100725": "rimonim_100725",
    "manara_160725": "manara_160725",
    "gonen_maagar_220725": "gonen_maagar_220725",
    "Kfar_sald_shaked_east_240725": "Kfar_sald_shaked_east_240725",
    "Shamir_har_100725": "Shamir_har_100725",
    "Sasa_7_3.8.25": "Sasa_7_3.8.25",
    "hazorea_100825": "hazorea_100825",
    "TZ_airport_N_270526": "TZ_airport_N_270526",
    "TZ_airport_S_280526": "TZ_airport_S_280526",
    "Eden_280526": "Eden_280526",
    "TZ_4_5_310526": "TZ_4_5_310526",
}

# Pre-allocate GLCM homogeneity weights (matching build_pixel_datasets.py identically)
_i_idx, _j_idx = np.ogrid[:256, :256]
GLCM_HOMO_WEIGHTS_FLAT: np.ndarray = (1.0 / (1.0 + (_i_idx - _j_idx) ** 2)).ravel()


def compute_local_glcm_features_lumped(
    window_u8: np.ndarray,
    compute_asm: bool = False,
) -> Tuple[float, float, Optional[float]]:
    """Computes symmetric 4-direction GLCM Homogeneity, Entropy, and optional ASM.

    Exact mathematical match to `build_pixel_datasets.py`.

    Args:
        window_u8: 2D uint8 array (5x5 or 15x15) of quantized NIR values.
        compute_asm: Whether to also compute Angular Second Moment (ASM).

    Returns:
        Tuple of `(homogeneity, entropy, asm_or_none)`.
    """
    if np.all(window_u8 == window_u8[0, 0]):
        return 1.0, 0.0, (1.0 if compute_asm else None)

    h_a, h_b = window_u8[:, :-1].ravel(), window_u8[:, 1:].ravel()
    v_a, v_b = window_u8[:-1, :].ravel(), window_u8[1:, :].ravel()
    d1_a, d1_b = window_u8[:-1, :-1].ravel(), window_u8[1:, 1:].ravel()
    d2_a, d2_b = window_u8[:-1, 1:].ravel(), window_u8[1:, :-1].ravel()

    arr_a = np.concatenate([h_a, v_a, d1_a, d2_a]).astype(np.int32)
    arr_b = np.concatenate([h_b, v_b, d1_b, d2_b]).astype(np.int32)

    pairs = arr_a * 256 + arr_b
    sym_pairs = arr_b * 256 + arr_a
    all_pairs = np.concatenate([pairs, sym_pairs])

    counts = np.bincount(all_pairs, minlength=65536)
    probs = counts / float(len(all_pairs))

    homo_val = float(np.sum(probs * GLCM_HOMO_WEIGHTS_FLAT))
    p_nz = probs[probs > 0]
    entropy_val = float(-np.sum(p_nz * np.log2(p_nz)))
    asm_val = float(np.sum(probs ** 2)) if compute_asm else None
    return homo_val, entropy_val, asm_val


def resolve_chip_and_udm2_paths(
    raw_year_dir: Path,
    item_id: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolves the SR GeoTIFF and corresponding UDM2 mask path for an `item_id`.

    Args:
        raw_year_dir: Directory `data/raw_chips_multiseason/{year}`.
        item_id: PlanetScope scene ID.

    Returns:
        Tuple of `(sr_chip_path, udm2_mask_path)` (or `None` if missing).
    """
    cand_8b = raw_year_dir / f"{item_id}_3B_AnalyticMS_SR_8b_clip.tif"
    cand_4b = raw_year_dir / f"{item_id}_3B_AnalyticMS_SR_clip.tif"
    udm2_path = raw_year_dir / f"{item_id}_3B_udm2_clip.tif"

    sr_path: Optional[Path] = None
    if cand_8b.exists():
        sr_path = cand_8b
    elif cand_4b.exists():
        sr_path = cand_4b

    return sr_path, (udm2_path if udm2_path.exists() else None)


def check_field_clear_percentage(
    udm2_path: Optional[Path],
    poly_geom_32636: BaseGeometry,
) -> float:
    """Computes percentage of UDM2-clear pixels strictly inside the field polygon.

    Args:
        udm2_path: Path to `*_3B_udm2_clip.tif`.
        poly_geom_32636: Field polygon geometry in `EPSG:32636`.

    Returns:
        Clear percentage (`0.0` to `100.0`). Returns `100.0` if mask is absent.
    """
    if udm2_path is None or not udm2_path.exists():
        return 100.0
    try:
        with rasterio.open(udm2_path) as src:
            assert src.crs is not None and src.crs.to_epsg() == METRIC_EPSG, (
                f"Expected UDM2 EPSG:{METRIC_EPSG}, got {src.crs}"
            )
            out_img, _ = rasterio.mask.mask(
                src, [poly_geom_32636], crop=True, nodata=255
            )
            clear_band = out_img[0]
            valid_mask = (clear_band == 1) | (clear_band == 0)
            total_valid = int(valid_mask.sum())
            if total_valid == 0:
                return 0.0
            return float((clear_band == 1).sum()) / float(total_valid) * 100.0
    except Exception:
        return 0.0


def build_canonical_field_grid(
    field_name: str,
    poly_geom_32636: BaseGeometry,
    candidate_sr_paths: List[Path],
) -> Dict[str, Any]:
    """Constructs ONE canonical 3.0m EPSG:32636 pixel grid per field across all 5 seasons.

    Uses the exact field boundary polygon (`poly_geom_32636`) to select true
    in-field pixels while retaining a 15-pixel padded master window for 3x3,
    5x5, and 15x15 neighborhood context.

    Args:
        field_name: Canonical field identifier.
        poly_geom_32636: Field boundary polygon in `EPSG:32636`.
        candidate_sr_paths: List of SR chips overlapping this field (newest first).

    Returns:
        Dict with master window transform, dimensions, pixel coordinates
        (`xs_utm36n`, `ys_utm36n`, `lats_wgs84`, `lons_wgs84`), `py_wins`,
        `px_wins`, and metric `distance_from_border`.
    """
    best_chip: Optional[Path] = None
    best_count = -1
    best_mask_img: Optional[np.ndarray] = None
    best_mask_transform: Any = None
    best_crs: Any = None

    for chip_path in candidate_sr_paths:
        try:
            with rasterio.open(chip_path) as src:
                assert src.crs is not None and src.crs.to_epsg() == METRIC_EPSG, (
                    f"Expected EPSG:{METRIC_EPSG}, got {src.crs}"
                )
                nir_idx = 7 if src.count >= 8 else 3
                out_img, out_tr = rasterio.mask.mask(
                    src, [poly_geom_32636], crop=True, nodata=0
                )
                valid_cnt = int((out_img[nir_idx] > 0).sum())
                if valid_cnt > best_count:
                    best_count = valid_cnt
                    best_chip = chip_path
                    best_mask_img = out_img[nir_idx]
                    best_mask_transform = out_tr
                    best_crs = src.crs
        except Exception:
            continue

    if best_chip is None or best_mask_img is None or best_count <= 0:
        raise RuntimeError(f"Could not establish canonical pixel grid for {field_name}")

    valid_rows, valid_cols = np.where(best_mask_img > 0)
    xs_utm, ys_utm = rasterio.transform.xy(
        best_mask_transform, valid_rows, valid_cols, offset="center"
    )
    xs_utm36n = np.asarray(xs_utm, dtype=np.float64)
    ys_utm36n = np.asarray(ys_utm, dtype=np.float64)

    transformer = pyproj.Transformer.from_crs(
        f"EPSG:{METRIC_EPSG}", f"EPSG:{WGS84_EPSG}", always_xy=True
    )
    lons_wgs84, lats_wgs84 = transformer.transform(xs_utm36n, ys_utm36n)
    lons_wgs84 = np.asarray(lons_wgs84, dtype=np.float64)
    lats_wgs84 = np.asarray(lats_wgs84, dtype=np.float64)

    # Exact metric distance to field boundary in EPSG:32636 (matching add_distance_from_border.py)
    points_geom = shapely.points(xs_utm36n, ys_utm36n)
    distances_m = np.round(shapely.distance(points_geom, poly_geom_32636.boundary), 2)

    # Master padded grid: 15-pixel margin around polygon bounding box (3.0m native pixels)
    with rasterio.open(best_chip) as src_master:
        res_x = abs(float(src_master.transform.a))
        res_y = abs(float(src_master.transform.e))
        minx, miny, maxx, maxy = poly_geom_32636.bounds

        # Snap padded window cleanly to src_master's pixel origin
        origin_x = float(src_master.transform.c)
        origin_y = float(src_master.transform.f)

        col_min = int(np.floor((minx - origin_x) / res_x)) - 15
        col_max = int(np.ceil((maxx - origin_x) / res_x)) + 15
        row_min = int(np.floor((origin_y - maxy) / res_y)) - 15
        row_max = int(np.ceil((origin_y - miny) / res_y)) + 15

        master_win_transform = rasterio.transform.from_origin(
            origin_x + col_min * res_x,
            origin_y - row_min * res_y,
            res_x,
            res_y,
        )
        master_win_width = int(col_max - col_min)
        master_win_height = int(row_max - row_min)

    py_wins, px_wins = rasterio.transform.rowcol(
        master_win_transform, xs_utm36n, ys_utm36n
    )
    py_wins = np.asarray(py_wins, dtype=np.int64)
    px_wins = np.asarray(px_wins, dtype=np.int64)

    return {
        "field_name": field_name,
        "n_pixels": len(xs_utm36n),
        "xs_utm36n": xs_utm36n,
        "ys_utm36n": ys_utm36n,
        "lats_wgs84": lats_wgs84,
        "lons_wgs84": lons_wgs84,
        "distance_from_border": distances_m,
        "py_wins": py_wins,
        "px_wins": px_wins,
        "master_win_transform": master_win_transform,
        "master_win_width": master_win_width,
        "master_win_height": master_win_height,
        "master_crs": best_crs,
    }


def compute_normalized_5band_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Computes `{band}_norm` ([P1, P99] field-locked) and `{band}_p95_norm`.

    Exact mathematical match to `precompute_normalized_5bands.py`. Leaves
    missing bands (e.g., `red_edge` on 4-band 2020 scenes) strictly as `NaN`.

    Args:
        df: Tier 3 DataFrame containing raw `blue, green, red, red_edge, nir`.

    Returns:
        DataFrame with all 10 normalized band columns populated.
    """
    for band in RAW_BANDS:
        raw_vals = pd.to_numeric(df[band], errors="coerce").values.astype(np.float64)
        raw_vals = np.where(raw_vals > 0, raw_vals, np.nan)

        # 1. Field-locked [P1, P99] Min-Max Normalization across the season
        finite_all = raw_vals[np.isfinite(raw_vals)]
        if len(finite_all) > 0:
            p1 = float(np.percentile(finite_all, 1.0))
            p99 = float(np.percentile(finite_all, 99.0))
            if p99 <= p1:
                p99 = p1 + 1e-6
            norm_vals = np.clip((raw_vals - p1) / (p99 - p1), 0.0, 1.0)
        else:
            norm_vals = np.full_like(raw_vals, np.nan)
        df[f"{band}_norm"] = np.round(norm_vals, 5)

        # 2. Per-date P95 baseline normalization followed by [P1, P99] stretch
        p95_rel = np.full_like(raw_vals, np.nan)
        for _, grp_idx in df.groupby("date").groups.items():
            idx_arr = np.asarray(grp_idx, dtype=np.int64)
            g_vals = raw_vals[idx_arr]
            finite_g = g_vals[np.isfinite(g_vals)]
            if len(finite_g) > 0:
                p95_d = float(np.percentile(finite_g, 95.0))
                if p95_d > 1e-6:
                    p95_rel[idx_arr] = g_vals / p95_d

        finite_p95 = p95_rel[np.isfinite(p95_rel)]
        if len(finite_p95) > 0:
            q1 = float(np.percentile(finite_p95, 1.0))
            q99 = float(np.percentile(finite_p95, 99.0))
            if q99 <= q1:
                q99 = q1 + 1e-6
            p95_norm_vals = np.clip((p95_rel - q1) / (q99 - q1), 0.0, 1.0)
        else:
            p95_norm_vals = np.full_like(raw_vals, np.nan)
        df[f"{band}_p95_norm"] = np.round(p95_norm_vals, 5)

    return df


def _nan_aware_3x3_mean_std(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes vectorized 3x3 local mean and std ignoring NaN pixels."""
    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(np.isfinite(arr), arr, 0.0).astype(np.float32)

    cnt = uniform_filter(valid, size=3, mode="constant", cval=0.0) * 9.0
    sum_val = uniform_filter(filled, size=3, mode="constant", cval=0.0) * 9.0
    sum_sq = uniform_filter(filled * filled, size=3, mode="constant", cval=0.0) * 9.0

    mean_arr = np.divide(
        sum_val, cnt, out=np.full_like(arr, np.nan, dtype=np.float32), where=cnt > 0.5
    )
    var_arr = (
        np.divide(
            sum_sq, cnt, out=np.full_like(arr, np.nan, dtype=np.float32), where=cnt > 0.5
        )
        - mean_arr * mean_arr
    )
    std_arr = np.sqrt(np.maximum(0.0, var_arr))
    return mean_arr, std_arr


def process_field_season(task: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts both Tier 2 (`pixel_level`) and Tier 3 (`5_band`) CSVs for one `(field, year)`.

    Args:
        task: Serialized job dict containing field metadata, polygon geometry,
            canonical master grid, scene list, and output paths.

    Returns:
        Summary dictionary with extracted row counts, image counts, skipped
        cloudy scenes, and band completeness diagnostics.
    """
    field_name: str = task["field_name"]
    short_name: str = task["short_name"]
    season_year: int = task["season_year"]
    poly_geom_32636: BaseGeometry = task["poly_geom_32636"]
    grid: Dict[str, Any] = task["grid"]
    scenes: List[Dict[str, Any]] = task["scenes"]
    raw_year_dir: Path = task["raw_year_dir"]
    tier2_out_path: Path = task["tier2_out_path"]
    tier3_out_path: Path = task["tier3_out_path"]

    n_px: int = grid["n_pixels"]
    pixel_ids = np.arange(1, n_px + 1, dtype=np.int64)
    lats = grid["lats_wgs84"]
    lons = grid["lons_wgs84"]
    dists = grid["distance_from_border"]
    py_wins = grid["py_wins"]
    px_wins = grid["px_wins"]
    master_transform = grid["master_win_transform"]
    master_h: int = grid["master_win_height"]
    master_w: int = grid["master_win_width"]
    master_crs = grid["master_crs"]

    # Sort scenes chronologically; keep one scene per calendar date (preferring 8-band)
    scenes_sorted = sorted(
        scenes,
        key=lambda s: (s["local_date"], -(s["bands_5_count"]), s["cloud_cover"], s["item_id"]),
    )
    seen_dates = set()
    unique_scenes: List[Dict[str, Any]] = []
    for sc in scenes_sorted:
        if sc["local_date"] not in seen_dates:
            seen_dates.add(sc["local_date"])
            unique_scenes.append(sc)

    tier2_frames: List[pd.DataFrame] = []
    tier3_frames: List[pd.DataFrame] = []

    valid_image_seq = 1
    skipped_cloudy = 0
    scenes_8b = 0
    scenes_4b = 0

    for sc in unique_scenes:
        item_id = sc["item_id"]
        sr_path, udm2_path = resolve_chip_and_udm2_paths(raw_year_dir, item_id)
        if sr_path is None:
            continue

        clear_pct = check_field_clear_percentage(udm2_path, poly_geom_32636)
        if clear_pct < UDM_CLEAR_THRESHOLD:
            skipped_cloudy += 1
            continue

        dt_obj = pd.to_datetime(sc["local_date"])
        date_str = dt_obj.strftime("%d/%m/%Y")
        days_before = int(sc["days_before_anchor"])

        try:
            with rasterio.open(sr_path) as src:
                assert src.crs is not None and src.crs.to_epsg() == METRIC_EPSG, (
                    f"CRS mismatch in {sr_path.name}: {src.crs}"
                )
                src_count = src.count
                if src_count >= 8:
                    blue_idx, green_idx, red_idx, red_edge_idx, nir_idx = 1, 3, 5, 6, 7
                    has_red_edge = True
                elif src_count == 4:
                    blue_idx, green_idx, red_idx, red_edge_idx, nir_idx = 0, 1, 2, None, 3
                    has_red_edge = False
                else:
                    continue

                warped_sr = np.zeros((src_count, master_h, master_w), dtype=np.float32)
                reproject(
                    source=src.read().astype(np.float32),
                    destination=warped_sr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=master_transform,
                    dst_crs=master_crs,
                    resampling=Resampling.nearest,
                    src_nodata=0,
                    dst_nodata=0,
                )

            # Warp UDM2 clear band onto exact same master window for per-pixel cloud masking
            clear_mask_2d = np.ones((master_h, master_w), dtype=bool)
            if udm2_path is not None:
                with rasterio.open(udm2_path) as msrc:
                    assert msrc.crs is not None and msrc.crs.to_epsg() == METRIC_EPSG
                    warped_clear = np.zeros((master_h, master_w), dtype=np.uint8)
                    reproject(
                        source=msrc.read(1),
                        destination=warped_clear,
                        src_transform=msrc.transform,
                        src_crs=msrc.crs,
                        dst_transform=master_transform,
                        dst_crs=master_crs,
                        resampling=Resampling.nearest,
                        src_nodata=255,
                        dst_nodata=0,
                    )
                    clear_mask_2d = warped_clear == 1

            blue_2d = warped_sr[blue_idx].copy()
            green_2d = warped_sr[green_idx].copy()
            red_2d = warped_sr[red_idx].copy()
            nir_2d = warped_sr[nir_idx].copy()
            red_edge_2d = (
                warped_sr[red_edge_idx].copy()
                if (has_red_edge and red_edge_idx is not None)
                else np.full((master_h, master_w), np.nan, dtype=np.float32)
            )

            # Valid pixel mask: non-zero NIR & clear in UDM2
            valid_2d = (nir_2d > 0) & clear_mask_2d
            for arr in (blue_2d, green_2d, red_2d, nir_2d):
                arr[~valid_2d] = np.nan
            if has_red_edge:
                red_edge_2d[~valid_2d] = np.nan

            # Check if any field pixels are valid on this date
            px_valid = valid_2d[py_wins, px_wins]
            if not np.any(px_valid):
                continue

            # --- Spectral Indices (vectorized, strict NaN handling) ---
            with np.errstate(divide="ignore", invalid="ignore"):
                denom_ndvi = nir_2d + red_2d
                ndvi_2d = np.where(
                    valid_2d & (denom_ndvi != 0),
                    (nir_2d - red_2d) / denom_ndvi,
                    np.nan,
                ).astype(np.float32)

                denom_gndvi = nir_2d + green_2d
                gndvi_2d = np.where(
                    valid_2d & (denom_gndvi != 0),
                    (nir_2d - green_2d) / denom_gndvi,
                    np.nan,
                ).astype(np.float32)

                gr_ratio_2d = np.where(
                    valid_2d & (red_2d != 0),
                    green_2d / red_2d,
                    np.nan,
                ).astype(np.float32)

                if has_red_edge:
                    denom_ndre = nir_2d + red_edge_2d
                    ndre_2d = np.where(
                        valid_2d & (denom_ndre != 0),
                        (nir_2d - red_edge_2d) / denom_ndre,
                        np.nan,
                    ).astype(np.float32)
                else:
                    ndre_2d = np.full((master_h, master_w), np.nan, dtype=np.float32)

            # Vectorized 3x3 local neighborhood statistics (NaN-aware)
            mean_ndvi_2d, std_ndvi_2d = _nan_aware_3x3_mean_std(ndvi_2d)
            mean_gndvi_2d, _ = _nan_aware_3x3_mean_std(gndvi_2d)
            mean_gr_2d, _ = _nan_aware_3x3_mean_std(gr_ratio_2d)
            mean_green_2d, _ = _nan_aware_3x3_mean_std(green_2d)
            if has_red_edge:
                mean_ndre_2d, _ = _nan_aware_3x3_mean_std(ndre_2d)
            else:
                mean_ndre_2d = np.full((master_h, master_w), np.nan, dtype=np.float32)

            # Extract pixel vectors for Tier 2
            ndvi_vec = np.where(px_valid, mean_ndvi_2d[py_wins, px_wins], np.nan)
            ndvi_std_vec = np.where(px_valid, std_ndvi_2d[py_wins, px_wins], np.nan)
            gndvi_vec = np.where(px_valid, mean_gndvi_2d[py_wins, px_wins], np.nan)
            gr_vec = np.where(px_valid, mean_gr_2d[py_wins, px_wins], np.nan)
            ndre_vec = np.where(px_valid, mean_ndre_2d[py_wins, px_wins], np.nan)
            green_vec = np.where(px_valid, mean_green_2d[py_wins, px_wins], np.nan)

            # GLCM 5x5 & 15x15 textures on 8-bit scaled NIR (strict validity checks)
            nir_filled = np.where(valid_2d, nir_2d, 0.0)
            nir_u8 = np.clip(nir_filled / 10000.0 * 255.0, 0, 255).astype(np.uint8)

            entropy_5 = np.full(n_px, np.nan, dtype=np.float64)
            homo_5 = np.full(n_px, np.nan, dtype=np.float64)
            asm_5 = np.full(n_px, np.nan, dtype=np.float64)
            entropy_15 = np.full(n_px, np.nan, dtype=np.float64)
            homo_15 = np.full(n_px, np.nan, dtype=np.float64)

            # Fast integral image of valid_2d to check in O(1) if a 5x5 or 15x15 window is 100% valid
            valid_int = np.pad(valid_2d.astype(np.int32), ((1, 0), (1, 0)), mode="constant")
            integral = valid_int.cumsum(axis=0).cumsum(axis=1)

            for i in range(n_px):
                if not px_valid[i]:
                    continue
                r = int(py_wins[i])
                c = int(px_wins[i])

                # 5x5 window check (25 valid pixels)
                if r >= 2 and c >= 2 and r + 3 <= master_h and c + 3 <= master_w:
                    cnt5 = (
                        integral[r + 3, c + 3]
                        - integral[r - 2, c + 3]
                        - integral[r + 3, c - 2]
                        + integral[r - 2, c - 2]
                    )
                    if cnt5 == 25:
                        h5, e5, a5 = compute_local_glcm_features_lumped(
                            nir_u8[r - 2 : r + 3, c - 2 : c + 3], compute_asm=True
                        )
                        homo_5[i] = h5
                        entropy_5[i] = e5
                        asm_5[i] = a5 if a5 is not None else np.nan

                # 15x15 window check (225 valid pixels; gracefully NaN near +15m clip edge)
                if r >= 7 and c >= 7 and r + 8 <= master_h and c + 8 <= master_w:
                    cnt15 = (
                        integral[r + 8, c + 8]
                        - integral[r - 7, c + 8]
                        - integral[r + 8, c - 7]
                        + integral[r - 7, c - 7]
                    )
                    if cnt15 == 225:
                        h15, e15, _ = compute_local_glcm_features_lumped(
                            nir_u8[r - 7 : r + 8, c - 7 : c + 8], compute_asm=False
                        )
                        homo_15[i] = h15
                        entropy_15[i] = e15

            nan_col = np.full(n_px, np.nan, dtype=np.float64)
            img_col = np.full(n_px, valid_image_seq, dtype=np.int64)
            dbs_col = np.full(n_px, days_before, dtype=np.int64)

            df_t2_date = pd.DataFrame(
                {
                    "image": img_col,
                    "Pixel_ID": pixel_ids,
                    "Point_ID": nan_col,
                    "Aleket_cnt": nan_col,
                    "lat": lats,
                    "long": lons,
                    "distance_from_border": dists,
                    "date": date_str,
                    "Days_Before_Sample": dbs_col,
                    "ndvi": ndvi_vec.astype(np.float64),
                    "ndvi_std": ndvi_std_vec.astype(np.float64),
                    "gndvi": gndvi_vec.astype(np.float64),
                    "green_red_ratio": gr_vec.astype(np.float64),
                    "ndre": ndre_vec.astype(np.float64),
                    "green": green_vec.astype(np.float64),
                    "entropy_5x5": entropy_5,
                    "entropy_15x15": entropy_15,
                    "homogeneity_5x5": homo_5,
                    "homogeneity_15x15": homo_15,
                    "asm_5x5": asm_5,
                }
            )
            tier2_frames.append(df_t2_date)

            # Tier 3 raw single-pixel 5-band DataFrame
            df_t3_date = pd.DataFrame(
                {
                    "image": img_col,
                    "Pixel_ID": pixel_ids,
                    "Point_ID": nan_col,
                    "Aleket_cnt": nan_col,
                    "lat": lats,
                    "long": lons,
                    "distance_from_border": dists,
                    "date": date_str,
                    "Days_Before_Sample": dbs_col,
                    "blue": blue_2d[py_wins, px_wins].astype(np.float64),
                    "green": green_2d[py_wins, px_wins].astype(np.float64),
                    "red": red_2d[py_wins, px_wins].astype(np.float64),
                    "red_edge": red_edge_2d[py_wins, px_wins].astype(np.float64),
                    "nir": nir_2d[py_wins, px_wins].astype(np.float64),
                }
            )
            tier3_frames.append(df_t3_date)

            valid_image_seq += 1
            if has_red_edge:
                scenes_8b += 1
            else:
                scenes_4b += 1

        except Exception as exc:
            return {
                "field_name": field_name,
                "short_name": short_name,
                "season_year": season_year,
                "status": f"ERROR ({item_id}): {exc}",
                "n_images": valid_image_seq - 1,
                "n_pixels": n_px,
                "scenes_8b": scenes_8b,
                "scenes_4b": scenes_4b,
                "skipped_cloudy": skipped_cloudy,
                "rows": 0,
            }

    if not tier2_frames:
        return {
            "field_name": field_name,
            "short_name": short_name,
            "season_year": season_year,
            "status": "SKIP_NO_VALID_IMAGES",
            "n_images": 0,
            "n_pixels": n_px,
            "scenes_8b": 0,
            "scenes_4b": 0,
            "skipped_cloudy": skipped_cloudy,
            "rows": 0,
        }

    # --- Finalize Tier 2 (`pixel_level`) ---
    df_t2 = pd.concat(tier2_frames, ignore_index=True)

    # Relative Spatial NDVI (per-date Z-score)
    grp_spatial = df_t2.groupby("date")["ndvi"]
    sp_mean = grp_spatial.transform("mean")
    sp_std = grp_spatial.transform("std")
    df_t2["relative_spatial_ndvi"] = np.where(
        sp_std > 0,
        (df_t2["ndvi"] - sp_mean) / sp_std,
        np.where(sp_std == 0, 0.0, np.nan),
    )

    # Relative Temporal NDVI (per-pixel min-max over the season)
    grp_temporal = df_t2.groupby("Pixel_ID")["ndvi"]
    tm_min = grp_temporal.transform("min")
    tm_max = grp_temporal.transform("max")
    tm_diff = tm_max - tm_min
    df_t2["relative_temporal_ndvi"] = np.where(
        tm_diff > 0,
        (df_t2["ndvi"] - tm_min) / tm_diff,
        np.where(tm_diff == 0, 1.0, np.nan),
    )

    df_t2 = df_t2[TIER2_COLUMNS]
    tier2_out_path.parent.mkdir(parents=True, exist_ok=True)
    df_t2.to_csv(tier2_out_path, index=False)

    # --- Finalize Tier 3 (`5_band`) ---
    df_t3 = pd.concat(tier3_frames, ignore_index=True)
    df_t3 = compute_normalized_5band_columns(df_t3)
    df_t3 = df_t3[TIER3_COLUMNS]
    tier3_out_path.parent.mkdir(parents=True, exist_ok=True)
    df_t3.to_csv(tier3_out_path, index=False)

    return {
        "field_name": field_name,
        "short_name": short_name,
        "season_year": season_year,
        "status": "OK",
        "n_images": valid_image_seq - 1,
        "n_pixels": n_px,
        "scenes_8b": scenes_8b,
        "scenes_4b": scenes_4b,
        "skipped_cloudy": skipped_cloudy,
        "rows": len(df_t2),
    }


def main() -> None:
    """Orchestrates parallel Tier 2 & Tier 3 construction across all 70 field-seasons."""
    repo_root = Path(__file__).resolve().parent
    manifest_path = repo_root / "planned_orders_multiseason" / "planned_scene_manifest.csv"
    gpkg_path = repo_root / "qgis" / "cached_field_polygons_32636.gpkg"
    raw_base = repo_root / "data" / "raw_chips_multiseason"
    out_base = repo_root / "datasets" / "multiseason"

    manifest_df = pd.read_csv(manifest_path)
    manifest_df["local_date"] = pd.to_datetime(
        manifest_df["acquired_israel"].str.slice(0, 10)
    ).dt.strftime("%Y-%m-%d")

    poly_gdf = gpd.read_file(gpkg_path)
    assert poly_gdf.crs is not None and poly_gdf.crs.to_epsg() == METRIC_EPSG, (
        f"Expected polygon CRS EPSG:{METRIC_EPSG}, got {poly_gdf.crs}"
    )
    poly_lookup: Dict[str, BaseGeometry] = poly_gdf.set_index("field_key")["geometry"].to_dict()

    # Step 1: Build ONE canonical 3.0m UTM 36N master pixel grid per field
    print("Building canonical 3.0m EPSG:32636 pixel grids for all 14 fields...", flush=True)
    field_grids: Dict[str, Dict[str, Any]] = {}
    field_polys: Dict[str, BaseGeometry] = {}

    for field_name, grp in manifest_df.groupby("field_name"):
        poly_key = str(grp["polygon_key"].iloc[0])
        poly_geom = poly_lookup[poly_key]
        field_polys[str(field_name)] = poly_geom

        # Prefer newest 8-band scenes to anchor the canonical grid
        grp_sorted = grp.sort_values(
            ["season_year", "bands_5_count", "clear_percent"],
            ascending=[False, False, False],
        )
        cand_paths: List[Path] = []
        for _, r in grp_sorted.head(15).iterrows():
            sr_p, _ = resolve_chip_and_udm2_paths(
                raw_base / str(int(r["season_year"])), str(r["item_id"])
            )
            if sr_p is not None:
                cand_paths.append(sr_p)

        grid = build_canonical_field_grid(str(field_name), poly_geom, cand_paths)
        field_grids[str(field_name)] = grid
        short_name = FIELD_SHORT_NAME_MAP[str(field_name)]
        print(
            f"  [GRID] {short_name:32s} | pixels={grid['n_pixels']:5d} | "
            f"dist={grid['distance_from_border'].min():.2f}..{grid['distance_from_border'].max():.2f}m",
            flush=True,
        )

    # Step 2: Assemble all 70 (field, season_year) extraction tasks
    tasks: List[Dict[str, Any]] = []
    for (field_name, season_year), grp in manifest_df.groupby(
        ["field_name", "season_year"], sort=True
    ):
        fname_str = str(field_name)
        yr_int = int(season_year)
        short_name = FIELD_SHORT_NAME_MAP[fname_str]

        scenes = grp[
            ["item_id", "local_date", "days_before_anchor", "bands_5_count", "cloud_cover"]
        ].to_dict(orient="records")

        tier2_out = out_base / str(yr_int) / "pixel_level" / f"{short_name}_pixel_features.csv"
        tier3_out = out_base / str(yr_int) / "5_band" / f"{short_name}_pixel_5bands.csv"

        tasks.append(
            {
                "field_name": fname_str,
                "short_name": short_name,
                "season_year": yr_int,
                "poly_geom_32636": field_polys[fname_str],
                "grid": field_grids[fname_str],
                "scenes": scenes,
                "raw_year_dir": raw_base / str(yr_int),
                "tier2_out_path": tier2_out,
                "tier3_out_path": tier3_out,
            }
        )

    max_workers = min(os.cpu_count() or 1, 8)
    print(
        f"\nExtracting Tier 2 & Tier 3 datasets for {len(tasks)} field-seasons "
        f"using {max_workers} parallel workers...\n",
        flush=True,
    )

    results: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_field_season, t) for t in tasks]
        completed = 0
        for fut in concurrent.futures.as_completed(futures):
            completed += 1
            res = fut.result()
            results.append(res)
            print(
                f"  [{completed:2d}/{len(tasks)}] [{res['season_year']}] "
                f"{res['short_name']:30s} | {res['status']} | "
                f"imgs={res['n_images']:2d} (8b={res['scenes_8b']:2d}, 4b={res['scenes_4b']:2d}, "
                f"cloud_skip={res['skipped_cloudy']}) | rows={res['rows']:6d}",
                flush=True,
            )

    res_df = pd.DataFrame(results).sort_values(["season_year", "short_name"])
    summary_path = out_base / "multiseason_build_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(summary_path, index=False)

    n_ok = int((res_df["status"] == "OK").sum())
    n_err = int((res_df["status"] != "OK").sum())
    print("\n================ MULTI-SEASON DATASET BUILD COMPLETE ================", flush=True)
    print(
        f"Field-Seasons OK: {n_ok}/{len(res_df)} | Non-OK: {n_err} | "
        f"Total Tier 2 CSVs: {n_ok} | Total Tier 3 CSVs: {n_ok}",
        flush=True,
    )
    print(f"Summary saved to: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
