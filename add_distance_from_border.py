"""
Add 'distance_from_border' Feature to All Agricultural Datasets

This script calculates the metric distance (in meters) from each sample/pixel coordinate
to the closest field boundary (polygon perimeter) using projected UTM Zone 36N (EPSG:32636)
coordinates and adds the 'distance_from_border' column to all CSV files across:
1. datasets/ (master structured directory)
2. field_temporal_datasets_long* and pixel_temporal_datasets_long* (source directories)

Adheres strictly to Data Science, Geospatial CRS Hygiene, and Scientific Reproducibility rules:
- Projected metric distance calculation on EPSG:32636 (never on unprojected lat/lon).
- Fully vectorized coordinate transformation and Shapely 2.0 GEOS distance evaluation.
- Type annotations, portable Path handling, and deterministic reproducible execution.
"""

import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import pyproj
import fiona

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# Base directories
BASE_DIR: Path = Path(__file__).parent.resolve()
DATASETS_DIR: Path = BASE_DIR / "datasets"
CACHE_GPKG_PATH: Path = BASE_DIR / "qgis" / "cached_field_polygons_32636.gpkg"
GPKG_FALLBACK_PATH: Path = BASE_DIR / "qgis" / "all_layers_with_polygons.gpkg"
SHP_2026_PATH: Path = BASE_DIR / "drive-download-20260829T081833Z-1-001" / "Tomato_polygon_2026.shp"

# Coordinate transformer from WGS84 (EPSG:4326) to UTM Zone 36N (EPSG:32636)
TRANSFORMER_4326_TO_32636: pyproj.Transformer = pyproj.Transformer.from_crs(
    "EPSG:4326", "EPSG:32636", always_xy=True
)

# 2025 Dataset to Polygon Layer Mapping
MAPPING_2025: Dict[str, str] = {
    "Broomrape_Sampling_Gonen_2025-06-30": "Gonen_2025",
    "Gonen_2025": "Gonen_2025",
    "gonen_maagar_220725": "gonen_maagar_220725_poly",
    "Havat_gadash_25": "Havat_gadash_25",
    "Monitor_GDD714_Broomrape_2025-06-05": "Havat_gadash_25",
    "Havat_mataim_7.7.2025": "Havat_mataim_7.7.2025_poly",
    "hazorea_100825": "hazorea_100825_poly",
    "Kfar_sald_shaked_east_240725": "Kfar_sald_shaked_east_240725_poly",
    "manara_160725": "manara_160725_poly",
    "rimonim_100725": "rimonim_100725_poly",
    "Sasa_7_3.8.25": "Sasa_7_3.8.25_poly",
    "Shamir_har_100725": "Shamir_har_100725_poly",
}


def load_all_field_polygons() -> Dict[str, shapely.Geometry]:
    """
    Loads all field boundary polygon geometries projected to EPSG:32636 (UTM Zone 36N).
    Uses the cached GeoPackage if available, otherwise builds from source files.

    Returns
    -------
    Dict[str, shapely.Geometry]
        Mapping from field identifier/layer name to shapely polygon geometry in EPSG:32636.
    """
    if CACHE_GPKG_PATH.exists():
        logger.info(f"Loading cached field boundary polygons from {CACHE_GPKG_PATH.relative_to(BASE_DIR)}...")
        gdf = gpd.read_file(CACHE_GPKG_PATH)
        assert gdf.crs is not None and gdf.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {gdf.crs}"
        return dict(zip(gdf["field_key"], gdf.geometry))

    logger.info("Building field polygon dictionary from primary spatial vector sources...")
    poly_dict: Dict[str, shapely.Geometry] = {}

    # 1. Historical and 2025 polygon layers from all_layers_with_polygons.gpkg
    if GPKG_FALLBACK_PATH.exists():
        layers = fiona.listlayers(str(GPKG_FALLBACK_PATH))
        for lyr in layers:
            try:
                gdf = gpd.read_file(str(GPKG_FALLBACK_PATH), layer=lyr)
                if not gdf.empty and gdf.geometry.iloc[0].geom_type in ["Polygon", "MultiPolygon"]:
                    if gdf.crs is None:
                        gdf.set_crs(epsg=2039, inplace=True)
                    gdf_32636 = gdf.to_crs(epsg=32636)
                    poly_dict[lyr] = gdf_32636.union_all()
            except Exception as exc:
                logger.debug(f"Could not load layer {lyr}: {exc}")

    # 2. 2026 field polygons from shapefile
    if SHP_2026_PATH.exists():
        gdf_2026 = gpd.read_file(SHP_2026_PATH).to_crs(epsg=32636)
        for _, row in gdf_2026.iterrows():
            pid = row.get("id")
            pname = row.get("Name") or row.get("name")
            if pid is not None:
                poly_dict[f"2026_id_{pid}"] = row.geometry
            if pname:
                poly_dict[f"2026_name_{pname}"] = row.geometry

    # 3. Handle Kfar_blum_b_2011 convex hull
    kb_path = BASE_DIR / "extracted_layers" / "Boundary_Fields_Addition_2010-12 — Kfar_blum_b_2011.gpkg"
    if kb_path.exists():
        gdf_kb = gpd.read_file(kb_path)
        if gdf_kb.crs is None:
            gdf_kb.set_crs(epsg=2039, inplace=True)
        gdf_kb_32636 = gdf_kb.to_crs(epsg=32636)
        hull = gdf_kb_32636.union_all().convex_hull
        poly_dict["Kfar_blum_b_2011"] = hull
        poly_dict["Boundary_Fields_Addition_2010-12 — Kfar_blum_b_2011"] = hull

    # Cache for subsequent instant loads
    CACHE_GPKG_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf_cache = gpd.GeoDataFrame(
        [{"field_key": k, "geometry": v} for k, v in poly_dict.items()],
        crs="EPSG:32636"
    )
    gdf_cache.to_file(CACHE_GPKG_PATH, driver="GPKG")
    logger.info(f"Cached {len(gdf_cache)} polygon boundaries to {CACHE_GPKG_PATH.relative_to(BASE_DIR)}.")

    return poly_dict


def resolve_polygon_key(csv_path: Path, poly_dict: Dict[str, shapely.Geometry]) -> Optional[str]:
    """
    Resolves the matching polygon key in poly_dict for a given CSV dataset path.

    Parameters
    ----------
    csv_path : Path
        Path to the dataset CSV file.
    poly_dict : Dict[str, shapely.Geometry]
        Available polygon dictionary.

    Returns
    -------
    Optional[str]
        Matching polygon key name, or None if unresolved.
    """
    filename = csv_path.name
    stem = csv_path.stem

    # Detect era
    is_2026 = "2026" in csv_path.parts or any(k in filename for k in ["TZ_", "Eden_280526"])
    is_2025 = "2025" in csv_path.parts or any(k in filename for k in ["2025", "220725", "7.7.2025", "240725", "160725", "100725", "3.8.25", "100825"])

    # 1. 2026 mapping
    if is_2026:
        if "TZ_4_5" in filename:
            return "2026_id_11"
        elif "TZ_airport_S" in filename:
            return "2026_id_13"
        elif "TZ_airport_N" in filename:
            return "2026_id_12"
        elif "Eden" in filename:
            return "2026_id_1"

    # 2. 2025 mapping
    if is_2025:
        for k, v in MAPPING_2025.items():
            if k in stem:
                return v

    # 3. Historical mapping
    if "—" in stem:
        field_name = stem.split("—")[-1].replace("_long_features", "").strip()
    else:
        field_name = stem.replace("_pixel_5bands", "").replace("_pixel_features", "").replace("_long_features", "").strip()

    if field_name in poly_dict:
        return field_name
    if f"{field_name}_poly" in poly_dict:
        return f"{field_name}_poly"

    # Case-insensitive search
    for k in poly_dict:
        if k.lower() == field_name.lower():
            return k

    return None


def calculate_distances_from_border(
    lats_wgs84: np.ndarray,
    lons_wgs84: np.ndarray,
    polygon_geom_32636: shapely.Geometry
) -> np.ndarray:
    """
    Calculates metric Euclidean distances (in meters) from WGS84 point coordinates
    to the boundary of a field polygon in EPSG:32636.

    Parameters
    ----------
    lats_wgs84 : np.ndarray
        Array of latitudes in EPSG:4326.
    lons_wgs84 : np.ndarray
        Array of longitudes in EPSG:4326.
    polygon_geom_32636 : shapely.Geometry
        Field boundary polygon in EPSG:32636.

    Returns
    -------
    np.ndarray
        Array of shortest distances (in meters) to the closest polygon border.
    """
    # 1. Vectorized coordinate transformation (EPSG:4326 -> EPSG:32636)
    xs_utm36n, ys_utm36n = TRANSFORMER_4326_TO_32636.transform(lons_wgs84, lats_wgs84)

    # 2. Extract boundary line geometry (perimeter/border)
    boundary_geom = polygon_geom_32636.boundary

    # 3. Vectorized Shapely 2.0 distance calculation (C/GEOS native speed)
    points_geom = shapely.points(xs_utm36n, ys_utm36n)
    distances_m = shapely.distance(points_geom, boundary_geom)

    return np.round(distances_m, 2)


def process_csv_file(
    csv_file: Path,
    poly_dict: Dict[str, shapely.Geometry]
) -> Tuple[bool, str]:
    """
    Processes a single CSV file: computes and adds 'distance_from_border' column.

    Parameters
    ----------
    csv_file : Path
        Path to the CSV dataset.
    poly_dict : Dict[str, shapely.Geometry]
        Pre-loaded polygon geometries.

    Returns
    -------
    Tuple[bool, str]
        (Success boolean, Status message).
    """
    poly_key = resolve_polygon_key(csv_file, poly_dict)
    if not poly_key or poly_key not in poly_dict:
        return False, f"[ERROR] Could not resolve polygon for {csv_file.name}"

    polygon_geom = poly_dict[poly_key]

    try:
        df = pd.read_csv(csv_file)
        if df.empty:
            return False, f"[SKIP] Empty file: {csv_file.name}"

        lat_col = next((c for c in df.columns if c.lower() in ["lat", "latitude"]), None)
        lon_col = next((c for c in df.columns if c.lower() in ["long", "lon", "longitude"]), None)

        if not lat_col or not lon_col:
            return False, f"[ERROR] Missing lat/long columns in {csv_file.name} (cols: {list(df.columns)})"

        lats_wgs84 = df[lat_col].to_numpy(dtype=np.float64)
        lons_wgs84 = df[lon_col].to_numpy(dtype=np.float64)

        # Compute metric distances
        dist_values = calculate_distances_from_border(lats_wgs84, lons_wgs84, polygon_geom)

        # Determine column placement: place after coordinates if possible, or update existing
        if "distance_from_border" in df.columns:
            df["distance_from_border"] = dist_values
        else:
            # Insert right after lon_col
            lon_idx = df.columns.get_loc(lon_col)
            df.insert(lon_idx + 1, "distance_from_border", dist_values)

        df.to_csv(csv_file, index=False)
        return True, f"[UPDATED] {csv_file.name} ({len(df)} rows) | Polygon: {poly_key} | Mean dist: {dist_values.mean():.2f}m (min: {dist_values.min():.2f}m, max: {dist_values.max():.2f}m)"

    except Exception as exc:
        return False, f"[ERROR] Failed processing {csv_file.name}: {exc}"


def update_all_datasets() -> None:
    """
    Executes the distance_from_border update across all datasets in `datasets/`
    and across all corresponding source directories.
    """
    poly_dict = load_all_field_polygons()
    logger.info(f"Loaded {len(poly_dict)} field polygons.\n")

    # 1. Gather all CSVs in datasets/
    master_csvs = sorted(list(DATASETS_DIR.glob("**/*.csv")))
    logger.info(f"Found {len(master_csvs)} CSV datasets in datasets/ directory.")

    # 2. Gather all CSVs in source directories
    source_dirs = [
        "field_temporal_datasets_long",
        "pixel_temporal_datasets_long",
        "pixel_temporal_datasets_long_historical_5bands",
        "field_temporal_datasets_long_2025",
        "pixel_temporal_datasets_long_2025",
        "pixel_temporal_datasets_long_2025_5bands",
        "field_temporal_datasets_long_2026",
        "pixel_temporal_datasets_long_2026",
        "pixel_temporal_datasets_long_2026_5bands",
    ]

    source_csvs: List[Path] = []
    for s_dir in source_dirs:
        p = BASE_DIR / s_dir
        if p.exists():
            source_csvs.extend(sorted(list(p.glob("*.csv"))))
    logger.info(f"Found {len(source_csvs)} CSV datasets in source directories.\n")

    # Combine unique files to process
    all_files_to_process = sorted(list(set(master_csvs + source_csvs)))
    logger.info(f"Total unique CSV files to update: {len(all_files_to_process)}\n")

    success_count = 0
    error_count = 0

    for csv_file in all_files_to_process:
        success, msg = process_csv_file(csv_file, poly_dict)
        if success:
            success_count += 1
            logger.info(msg)
        else:
            error_count += 1
            logger.error(msg)

    logger.info("\n" + "=" * 60)
    logger.info(f"FINISHED: {success_count} files successfully updated, {error_count} errors.")
    logger.info("=" * 60)


if __name__ == "__main__":
    update_all_datasets()
