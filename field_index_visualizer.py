"""
Multi-Temporal Field Index Visualizer GUI & Core Engine.

This module provides an interactive and programmatic visualizer for agricultural fields,
rendering 2D spatial heatmap changes of spectral indices (NDVI, GNDVI, NDRE, Green/Red Ratio)
across multi-temporal observation timelines in an 8-panel subplot grid (2 rows x 4 columns).

Supports:
1. Native multi-spectral GeoTIFF raster extraction and polygon clipping via rasterio.
2. Point/pixel CSV spatial interpolation fallback using scipy.interpolate.griddata.
3. Field-by-field min-max color normalization locked across all dates of a field.
4. Interactive ipywidgets GUI controls for Era, Field ID, Index, Normalization, and Data Source.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
import rasterio.mask
import shapely
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from scipy.interpolate import griddata
from shapely.geometry import MultiPolygon, Polygon, box

# Set fixed random seed for reproducibility
np.random.seed(42)

# Default base directory
BASE_DIR = Path(__file__).resolve().parent

# CRS Constants
CRS_UTM36N = "EPSG:32636"
CRS_WGS84 = "EPSG:4326"

# Era Definitions
ERA_HISTORICAL = "Historical (2010-2012)"
ERA_2025 = "2025"
ERA_2026 = "2026"
SUPPORTED_ERAS = [ERA_HISTORICAL, ERA_2025, ERA_2026]

# Index Definitions
INDEX_NDVI = "NDVI"
INDEX_GNDVI = "GNDVI"
INDEX_NDRE = "NDRE"
INDEX_GREEN_RED = "Green/Red"
INDEX_NDVI_NORM = "NDVI_norm"
SUPPORTED_INDICES = [INDEX_NDVI, INDEX_GNDVI, INDEX_NDRE, INDEX_GREEN_RED, INDEX_NDVI_NORM]

# Fixed Scientific Scale Ranges
FIXED_SCALE_RANGES: Dict[str, Tuple[float, float]] = {
    INDEX_NDVI: (0.0, 0.9),
    INDEX_GNDVI: (0.0, 0.9),
    INDEX_NDRE: (0.0, 0.8),
    INDEX_GREEN_RED: (0.5, 2.5),
    INDEX_NDVI_NORM: (0.0, 1.0),
}

# Explicit Field Name to Polygon Key Mappings
POLYGON_ALIASES: Dict[str, List[str]] = {
    # 2026 mappings
    "TZ_4_5_310526": ["2026_name_TZ_4_5", "2026_id_11", "TZ_4_5"],
    "TZ_airport_N_270526": ["2026_name_TZ_airport_N_270526", "2026_id_12"],
    "TZ_airport_S_280526": ["2026_name_TZ_airport_S_280526", "2026_id_13"],
    "Eden_280526": ["2026_name_Eden_which", "2026_id_1", "Eden_which"],
    # 2025 mappings
    "gonen_maagar_220725": ["gonen_maagar_220725_poly"],
    "Havat_mataim_7.7.2025": ["Havat_mataim_7.7.2025_poly"],
    "hazorea_100825": ["hazorea_100825_poly"],
    "Kfar_sald_shaked_east_240725": ["Kfar_sald_shaked_east_240725_poly"],
    "manara_160725": ["manara_160725_poly"],
    "rimonim_100725": ["rimonim_100725_poly"],
    "Sasa_7_3.8.25": ["Sasa_7_3.8.25_poly"],
    "Shamir_har_100725": ["Shamir_har_100725_poly"],
    "Havat_gadash_25": ["Havat_gadash_25", "HavatGadash_30"],
    "Gonen_2025": ["Gonen_2025"],
}

# Master Ground-Truth Sample Dates for All Fields (YYYY-MM-DD)
FIELD_SAMPLE_DATES: Dict[Tuple[str, str], str] = {
    # Historical (2010-2012) - 24 fields
    (ERA_HISTORICAL, "EHI_ablek_south"): "2011-06-30",
    (ERA_HISTORICAL, "EHI_emek_d_points"): "2010-06-01",
    (ERA_HISTORICAL, "EHI_hey_points"): "2010-06-01",
    (ERA_HISTORICAL, "EHI_tet_2012"): "2012-07-02",
    (ERA_HISTORICAL, "Eden_gimel"): "2011-06-03",
    (ERA_HISTORICAL, "Geva_13_2012"): "2012-06-28",
    (ERA_HISTORICAL, "HavatGadash_30"): "2011-08-07",
    (ERA_HISTORICAL, "Havat_Gadash_2_2012"): "2012-07-26",
    (ERA_HISTORICAL, "Hulata_krad_3_4"): "2011-08-02",
    (ERA_HISTORICAL, "Kfar_blum_b_2011"): "2011-08-07",
    (ERA_HISTORICAL, "Kfar_blum_rekiak_E_2012"): "2012-07-20",
    (ERA_HISTORICAL, "Kfar_horash_2011"): "2011-07-01",
    (ERA_HISTORICAL, "Maale_gilboa_makruz_2011"): "2011-06-10",
    (ERA_HISTORICAL, "Mesilot_mafrek_E_2011"): "2011-06-22",
    (ERA_HISTORICAL, "Mesilot_um_savisa_2011"): "2011-06-03",
    (ERA_HISTORICAL, "Reem_bialik_west"): "2011-07-14",
    (ERA_HISTORICAL, "Reem_damon_5"): "2011-07-14",
    (ERA_HISTORICAL, "Sde_Eliyahu_2011_hamra_vav"): "2011-06-02",
    (ERA_HISTORICAL, "Sde_Eliyahu_2011_shokef_alef"): "2011-06-02",
    (ERA_HISTORICAL, "Sde_Eliyahu_Kemach_W_2012"): "2011-06-09",
    (ERA_HISTORICAL, "Sde_Eliyahu_kemach_E"): "2011-06-09",
    (ERA_HISTORICAL, "Yaen_31_2012"): "2012-07-05",
    (ERA_HISTORICAL, "Yaen_kavnoa"): "2011-07-25",
    (ERA_HISTORICAL, "Yagur_buki"): "2011-07-21",
    # 2025 - 10 fields
    (ERA_2025, "Gonen_2025"): "2025-06-30",
    (ERA_2025, "Havat_gadash_25"): "2025-06-05",
    (ERA_2025, "Havat_mataim_7.7.2025"): "2025-07-07",
    (ERA_2025, "Kfar_sald_shaked_east_240725"): "2025-07-24",
    (ERA_2025, "Sasa_7_3.8.25"): "2025-08-03",
    (ERA_2025, "Shamir_har_100725"): "2025-07-24",
    (ERA_2025, "gonen_maagar_220725"): "2025-07-22",
    (ERA_2025, "hazorea_100825"): "2025-08-10",
    (ERA_2025, "manara_160725"): "2025-07-16",
    (ERA_2025, "rimonim_100725"): "2025-07-10",
    # 2026 - 4 fields
    (ERA_2026, "Eden_280526"): "2026-05-28",
    (ERA_2026, "TZ_4_5_310526"): "2026-05-31",
    (ERA_2026, "TZ_airport_N_270526"): "2026-05-27",
    (ERA_2026, "TZ_airport_S_280526"): "2026-05-28",
}


class FieldCatalog:
    """Catalog managing field metadata, polygon boundaries, rasters, and CSV datasets."""

    def __init__(self, base_dir: Union[str, Path] = BASE_DIR) -> None:
        """
        Initialize the catalog and pre-load field boundaries and metadata.

        Parameters
        ----------
        base_dir : Union[str, Path]
            Root workspace directory path.
        """
        self.base_dir = Path(base_dir)
        self.polygons_32636: Dict[str, Union[Polygon, MultiPolygon]] = {}
        self.era_fields: Dict[str, List[str]] = {era: [] for era in SUPPORTED_ERAS}
        self.field_csv_map: Dict[Tuple[str, str], Path] = {}
        self.field_chips_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        self._load_cached_polygons()
        self._index_csv_datasets()
        self._index_raster_chips()

    def _load_cached_polygons(self) -> None:
        """Loads cached field boundary polygons projected in EPSG:32636."""
        cache_path = self.base_dir / "qgis" / "cached_field_polygons_32636.gpkg"
        if cache_path.exists():
            gdf = gpd.read_file(cache_path)
            assert gdf.crs is not None and gdf.crs.to_epsg() == 32636, (
                f"Expected EPSG:32636 for polygon cache, got {gdf.crs}"
            )
            for _, row in gdf.iterrows():
                key = str(row["field_key"]).strip()
                geom = row.geometry
                if geom is not None and not geom.is_empty:
                    self.polygons_32636[key] = geom

    def _index_csv_datasets(self) -> None:
        """Discovers and maps CSV files across Historical, 2025, and 2026 eras."""
        # 1. Historical pixel CSVs
        hist_pixel_dir = self.base_dir / "pixel_temporal_datasets_long"
        if hist_pixel_dir.exists():
            for csv_file in hist_pixel_dir.glob("*.csv"):
                field_name = csv_file.stem.replace("_pixel_features", "").strip()
                self.field_csv_map[(ERA_HISTORICAL, field_name)] = csv_file
                if field_name not in self.era_fields[ERA_HISTORICAL]:
                    self.era_fields[ERA_HISTORICAL].append(field_name)

        # Also check historical field_temporal_datasets_long
        hist_field_dir = self.base_dir / "field_temporal_datasets_long"
        if hist_field_dir.exists():
            for csv_file in hist_field_dir.glob("*.csv"):
                stem = csv_file.stem.replace("_long_features", "").strip()
                field_name = stem.split("—")[-1].strip() if "—" in stem else stem
                key = (ERA_HISTORICAL, field_name)
                if key not in self.field_csv_map:
                    self.field_csv_map[key] = csv_file
                if field_name not in self.era_fields[ERA_HISTORICAL]:
                    self.era_fields[ERA_HISTORICAL].append(field_name)

        # 2. 2025 pixel CSVs
        p2025_dir = self.base_dir / "pixel_temporal_datasets_long_2025"
        if p2025_dir.exists():
            for csv_file in p2025_dir.glob("*.csv"):
                field_name = csv_file.stem.replace("_pixel_features", "").strip()
                self.field_csv_map[(ERA_2025, field_name)] = csv_file
                if field_name not in self.era_fields[ERA_2025]:
                    self.era_fields[ERA_2025].append(field_name)

        # 3. 2026 pixel CSVs
        p2026_dir = self.base_dir / "pixel_temporal_datasets_long_2026"
        if p2026_dir.exists():
            for csv_file in p2026_dir.glob("*.csv"):
                field_name = csv_file.stem.replace("_pixel_features", "").strip()
                self.field_csv_map[(ERA_2026, field_name)] = csv_file
                if field_name not in self.era_fields[ERA_2026]:
                    self.era_fields[ERA_2026].append(field_name)

        # Sort fields alphabetically
        for era in self.era_fields:
            self.era_fields[era].sort()

    def _index_raster_chips(self) -> None:
        """Indexes available GeoTIFF satellite scenes by field and acquisition date."""
        # Index Historical chips from chip_to_field_mapping.csv
        mapping_csv = self.base_dir / "data" / "chip_to_field_mapping.csv"
        if mapping_csv.exists():
            try:
                df_map = pd.read_csv(mapping_csv)
                for _, row in df_map.iterrows():
                    full_name = str(row["Field_Name"])
                    short_name = full_name.split("—")[-1].strip() if "—" in full_name else full_name.strip()
                    filename = str(row["Filename"])
                    acq_date = str(row["Acquisition_Date"]).strip()
                    chip_path = self.base_dir / "data" / "raw_chips" / filename
                    if chip_path.exists() and "Analytic" in filename and "udm" not in filename:
                        key = (ERA_HISTORICAL, short_name)
                        if key not in self.field_chips_map:
                            self.field_chips_map[key] = []
                        self.field_chips_map[key].append({
                            "path": chip_path,
                            "date": pd.to_datetime(acq_date).strftime("%Y-%m-%d"),
                        })
            except Exception:
                pass

    def get_polygon(self, field_name: str) -> Optional[Union[Polygon, MultiPolygon]]:
        """
        Retrieves the field boundary polygon in EPSG:32636.

        Parameters
        ----------
        field_name : str
            Field identifier or short name.

        Returns
        -------
        Optional[Union[Polygon, MultiPolygon]]
            Shapely polygon geometry or None.
        """
        # 1. Exact match
        if field_name in self.polygons_32636:
            return self.polygons_32636[field_name]

        # 2. Check alias dictionary
        if field_name in POLYGON_ALIASES:
            for alias in POLYGON_ALIASES[field_name]:
                if alias in self.polygons_32636:
                    return self.polygons_32636[alias]

        # 3. Check suffix _poly
        poly_key = f"{field_name}_poly"
        if poly_key in self.polygons_32636:
            return self.polygons_32636[poly_key]

        # 4. Normalized substring / token match
        clean_field = re.sub(r"_\d{6}$", "", field_name).lower()
        for k, geom in self.polygons_32636.items():
            clean_k = k.replace("2026_name_", "").replace("2026_id_", "").lower()
            if clean_field in clean_k or clean_k in clean_field:
                return geom

        return None

    def get_sample_date(
        self, era: str, field_name: str
    ) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
        """
        Retrieves the ground-truth sample date and 60-day window start date for a field.

        Parameters
        ----------
        era : str
            Era name.
        field_name : str
            Field identifier.

        Returns
        -------
        Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]
            (sample_date, window_start_date) where window_start_date is sample_date - 60 days.
        """
        date_str = FIELD_SAMPLE_DATES.get((era, field_name))
        if not date_str:
            for (e, f), ds in FIELD_SAMPLE_DATES.items():
                if f == field_name:
                    date_str = ds
                    break

        if date_str:
            s_dt = pd.to_datetime(date_str)
            w_start = s_dt - pd.Timedelta(days=60)
            return s_dt, w_start

        return None, None

    def get_chips_for_field(self, era: str, field_name: str) -> List[Dict[str, Any]]:
        """
        Finds overlapping GeoTIFF raster chips for a specific field and era,
        strictly filtered within the 60-day window leading up to the sample date (0 <= DBS <= 60).

        Parameters
        ----------
        era : str
            Era selection (Historical, 2025, 2026).
        field_name : str
            Field name.

        Returns
        -------
        List[Dict[str, Any]]
            List of dicts with 'path', 'date', and 'dbs'.
        """
        sample_dt, _ = self.get_sample_date(era, field_name)

        key = (era, field_name)
        candidate_chips: List[Dict[str, Any]] = []

        if key in self.field_chips_map and len(self.field_chips_map[key]) > 0:
            candidate_chips = self.field_chips_map[key]
        else:
            poly = self.get_polygon(field_name)
            if poly is None:
                return []

            poly_box = box(*poly.bounds)
            chips_dir = None
            if era == ERA_HISTORICAL:
                chips_dir = self.base_dir / "data" / "raw_chips"
            elif era == ERA_2025:
                chips_dir = self.base_dir / "data" / "raw_chips_2025"
            elif era == ERA_2026:
                chips_dir = self.base_dir / "data" / "raw_chips_2026"

            if not chips_dir or not chips_dir.exists():
                return []

            matched_chips: List[Dict[str, Any]] = []
            for tif_file in chips_dir.glob("*.tif"):
                filename = tif_file.name
                if "udm" in filename.lower() or not ("analytic" in filename.lower() or "_sr" in filename.lower()):
                    continue
                # Prefer clip tifs
                if "_clip.tif" not in filename and any(chips_dir.glob("*_clip.tif")):
                    continue

                try:
                    with rasterio.open(tif_file) as src:
                        assert src.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {src.crs}"
                        chip_box = box(*src.bounds)
                        if poly_box.intersects(chip_box) and poly.intersects(chip_box):
                            match = re.search(r"(\d{4}[-_]?\d{2}[-_]?\d{2})", filename)
                            if match:
                                raw_date = match.group(1).replace("_", "-")
                                if len(raw_date) == 8 and "-" not in raw_date:
                                    date_str = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
                                else:
                                    date_str = pd.to_datetime(raw_date).strftime("%Y-%m-%d")
                                matched_chips.append({"path": tif_file, "date": date_str})
                except Exception:
                    continue

            # Cache results
            self.field_chips_map[key] = matched_chips
            candidate_chips = matched_chips

        # Apply strict 60-day filter: 0 <= DBS <= 60
        filtered_chips: List[Dict[str, Any]] = []
        for chip in candidate_chips:
            chip_dt = pd.to_datetime(chip["date"])
            if sample_dt is not None:
                dbs = (sample_dt - chip_dt).days
                if 0 <= dbs <= 60:
                    chip_copy = dict(chip)
                    chip_copy["dbs"] = int(dbs)
                    filtered_chips.append(chip_copy)
            else:
                filtered_chips.append(dict(chip))

        return sorted(filtered_chips, key=lambda x: x["date"])


class RasterLoader:
    """Handles multi-spectral GeoTIFF reading, masking, and spectral index calculations."""

    @staticmethod
    def calculate_index(
        raster_data: np.ndarray,
        band_count: int,
        index_name: str,
    ) -> np.ndarray:
        """
        Calculates the requested spectral index from a multi-band satellite raster.

        Parameters
        ----------
        raster_data : np.ndarray
            Multi-band image array of shape (bands, height, width).
        band_count : int
            Number of spectral bands.
        index_name : str
            Index to compute ('NDVI', 'GNDVI', 'NDRE', 'Green/Red').

        Returns
        -------
        np.ndarray
            2D index array of shape (height, width) with float values and NaNs for invalid pixels.
        """
        data = raster_data.astype(np.float32)
        valid_pixel_mask = np.all(data > 0, axis=0) if data.ndim == 3 else data > 0

        if band_count >= 8:
            # PlanetScope 8-band: 1:CB, 2:B, 3:G_i, 4:G, 5:Y, 6:R, 7:RE, 8:NIR (0-indexed: 0..7)
            blue = data[1]
            green = data[3]
            red = data[5]
            red_edge = data[6]
            nir = data[7]
        elif band_count == 5:
            # RapidEye 5-band: 1:B, 2:G, 3:R, 4:RE, 5:NIR (0-indexed: 0..4)
            blue = data[0]
            green = data[1]
            red = data[2]
            red_edge = data[3]
            nir = data[4]
        elif band_count == 4:
            # Standard 4-band: 1:B, 2:G, 3:R, 4:NIR (0-indexed: 0..3)
            blue = data[0]
            green = data[1]
            red = data[2]
            red_edge = None
            nir = data[3]
        else:
            raise ValueError(f"Unsupported band count: {band_count}")

        out_index = np.full(data.shape[1:], np.nan, dtype=np.float32)

        idx_lower = index_name.lower()
        if idx_lower in ("ndvi", "ndvi_norm"):
            denom = nir + red
            valid = (denom > 0) & valid_pixel_mask
            out_index[valid] = (nir[valid] - red[valid]) / denom[valid]
            if idx_lower == "ndvi_norm":
                valid_vals = out_index[~np.isnan(out_index)]
                if len(valid_vals) > 0:
                    p95 = float(np.percentile(valid_vals, 95))
                    if p95 > 1e-6:
                        out_index[valid] = out_index[valid] / p95

        elif idx_lower == "gndvi":
            denom = nir + green
            valid = (denom > 0) & valid_pixel_mask
            out_index[valid] = (nir[valid] - green[valid]) / denom[valid]

        elif idx_lower == "ndre":
            if red_edge is None:
                # Formula integrity rule: never substitute proxy bands; return NaN
                return out_index
            denom = nir + red_edge
            valid = (denom > 0) & valid_pixel_mask
            out_index[valid] = (nir[valid] - red_edge[valid]) / denom[valid]

        elif idx_lower in ("green/red", "green_red_ratio"):
            valid = (red > 0) & valid_pixel_mask
            out_index[valid] = green[valid] / red[valid]

        else:
            raise ValueError(f"Unknown spectral index: {index_name}")

        return out_index

    @classmethod
    def load_field_raster(
        cls,
        chip_path: Path,
        poly_geom_32636: Union[Polygon, MultiPolygon],
        index_name: str,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """
        Opens a GeoTIFF chip with rasterio, masks to the field polygon, and computes the index.

        Parameters
        ----------
        chip_path : Path
            Path to the multi-spectral GeoTIFF raster.
        poly_geom_32636 : Union[Polygon, MultiPolygon]
            Field polygon in EPSG:32636.
        index_name : str
            Name of spectral index to compute.

        Returns
        -------
        Tuple[np.ndarray, Tuple[float, float, float, float]]
            (2D index array, spatial bounding box (minx, miny, maxx, maxy))
        """
        with rasterio.open(chip_path) as src:
            assert src.crs.to_epsg() == 32636, f"Expected raster CRS EPSG:32636, got {src.crs}"
            out_image, out_transform = rasterio.mask.mask(
                src, [poly_geom_32636], crop=True, nodata=0, all_touched=True
            )
            band_count = src.count

        index_array = cls.calculate_index(out_image, band_count, index_name)
        height, width = index_array.shape
        minx, maxy = out_transform * (0, 0)
        maxx, miny = out_transform * (width, height)
        bbox = (float(minx), float(miny), float(maxx), float(maxy))

        return index_array, bbox


class CSVInterpolator:
    """Fallback engine interpolating point/pixel CSV tables onto a regular spatial grid."""

    @staticmethod
    def interpolate_field_date(
        df_field_date: pd.DataFrame,
        poly_geom_32636: Optional[Union[Polygon, MultiPolygon]],
        index_col: str,
        grid_resolution: float = 3.0,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        """
        Interpolates spatial points for a single date onto a regular 2D raster grid.

        Parameters
        ----------
        df_field_date : pd.DataFrame
            DataFrame containing 'lat', 'long', and the index column for one date.
        poly_geom_32636 : Optional[Union[Polygon, MultiPolygon]]
            Field polygon geometry in EPSG:32636.
        index_col : str
            Name of the column containing index values.
        grid_resolution : float
            Raster grid cell size in meters (default: 3m).

        Returns
        -------
        Tuple[np.ndarray, Tuple[float, float, float, float]]
            (2D regular raster array, spatial bounding box (minx, miny, maxx, maxy))
        """
        sub = df_field_date.dropna(subset=["lat", "long", index_col])
        if sub.empty:
            raise ValueError("No valid point records found for this date.")

        lat_wgs84 = sub["lat"].values.astype(np.float64)
        lon_wgs84 = sub["long"].values.astype(np.float64)
        values = sub[index_col].values.astype(np.float64)

        # Project coordinates to metric UTM Zone 36N (EPSG:32636)
        transformer = pyproj.Transformer.from_crs(CRS_WGS84, CRS_UTM36N, always_xy=True)
        x_utm36n, y_utm36n = transformer.transform(lon_wgs84, lat_wgs84)

        if poly_geom_32636 is not None and not poly_geom_32636.is_empty:
            minx, miny, maxx, maxy = poly_geom_32636.bounds
        else:
            minx, maxx = float(x_utm36n.min()), float(x_utm36n.max())
            miny, maxy = float(y_utm36n.min()), float(y_utm36n.max())

        # Build regular 2D metric grid
        nx = max(int(np.ceil((maxx - minx) / grid_resolution)), 15)
        ny = max(int(np.ceil((maxy - miny) / grid_resolution)), 15)

        grid_x, grid_y = np.meshgrid(
            np.linspace(minx, maxx, nx),
            np.linspace(maxy, miny, ny),  # top to bottom row order
        )

        # Interpolate using linear interpolation with nearest fallback
        grid_z = griddata(
            (x_utm36n, y_utm36n),
            values,
            (grid_x, grid_y),
            method="linear",
        )

        if np.isnan(grid_z).all():
            grid_z = griddata(
                (x_utm36n, y_utm36n),
                values,
                (grid_x, grid_y),
                method="nearest",
            )

        # Mask points outside field polygon if polygon is present
        if poly_geom_32636 is not None:
            mask_pts = [shapely.geometry.Point(gx, gy) for gx, gy in zip(grid_x.ravel(), grid_y.ravel())]
            inside = np.array([poly_geom_32636.contains(p) for p in mask_pts]).reshape(grid_z.shape)
            grid_z[~inside] = np.nan

        bbox = (float(minx), float(miny), float(maxx), float(maxy))
        return grid_z, bbox


class MultiTemporalVisualizer:
    """Coordinates data extraction and multi-temporal 8-panel subplot rendering."""

    def __init__(self, catalog: Optional[FieldCatalog] = None) -> None:
        """
        Initialize the visualizer with a FieldCatalog.

        Parameters
        ----------
        catalog : Optional[FieldCatalog]
            Pre-initialized FieldCatalog or None to create new.
        """
        self.catalog = catalog or FieldCatalog()

    @staticmethod
    def _map_index_name_to_col(index_name: str) -> str:
        """Maps user index name to CSV column name."""
        idx_lower = index_name.lower()
        mapping = {
            "ndvi": "ndvi",
            "gndvi": "gndvi",
            "ndre": "ndre",
            "green/red": "green_red_ratio",
            "green_red_ratio": "green_red_ratio",
            "ndvi_norm": "ndvi_norm",
        }
        return mapping.get(idx_lower, "ndvi")

    def get_field_temporal_series(
        self,
        era: str,
        field_name: str,
        index_name: str,
        prefer_raster: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Extracts multi-temporal 2D spatial raster grids for the selected field.

        Parameters
        ----------
        era : str
            Selected era.
        field_name : str
            Selected field identifier.
        index_name : str
            Target spectral index.
        prefer_raster : bool
            Whether to attempt GeoTIFF extraction before CSV fallback.

        Returns
        -------
        List[Dict[str, Any]]
            Chronologically ordered list of dicts with:
            'date', 'dbs', 'raster', 'bbox', 'source'.
        """
        poly_geom = self.catalog.get_polygon(field_name)
        temporal_entries: List[Dict[str, Any]] = []

        # Mode A: Try GeoTIFF rasters
        if prefer_raster:
            chips = self.catalog.get_chips_for_field(era, field_name)
            if chips and poly_geom is not None:
                date_chips: Dict[str, Dict[str, Any]] = {}
                for c in chips:
                    d = c["date"]
                    if d not in date_chips:
                        date_chips[d] = c

                for d, chip_info in date_chips.items():
                    try:
                        raster_grid, bbox = RasterLoader.load_field_raster(
                            chip_info["path"], poly_geom, index_name
                        )
                        valid_pixels = raster_grid[~np.isnan(raster_grid)]
                        if len(valid_pixels) > 0 and np.nanmax(raster_grid) > 0:
                            temporal_entries.append({
                                "date": d,
                                "dbs": chip_info.get("dbs"),
                                "raster": raster_grid,
                                "bbox": bbox,
                                "source": "GeoTIFF",
                                "mean": float(np.nanmean(valid_pixels)),
                                "pixel_count": int(len(valid_pixels)),
                            })
                    except Exception:
                        continue

        # Mode B: Fallback to CSV if no GeoTIFF rasters loaded
        if len(temporal_entries) == 0:
            csv_key = (era, field_name)
            csv_path = self.catalog.field_csv_map.get(csv_key)
            if csv_path and csv_path.exists():
                df = pd.read_csv(csv_path)
                index_col = self._map_index_name_to_col(index_name)
                if index_col == "ndvi_norm" and "ndvi_norm" not in df.columns:
                    if "ndvi" in df.columns:
                        df["ndvi_norm"] = np.nan
                        date_col = "date" if "date" in df.columns else ("image" if "image" in df.columns else None)
                        if date_col:
                            for _, grp in df.groupby(date_col):
                                valid_vals = grp["ndvi"].dropna()
                                if len(valid_vals) > 0:
                                    p95 = float(np.percentile(valid_vals, 95))
                                    if p95 > 1e-6:
                                        df.loc[grp.index, "ndvi_norm"] = grp["ndvi"] / p95
                                    else:
                                        df.loc[grp.index, "ndvi_norm"] = grp["ndvi"]
                        else:
                            valid_vals = df["ndvi"].dropna()
                            if len(valid_vals) > 0:
                                p95 = float(np.percentile(valid_vals, 95))
                                df["ndvi_norm"] = df["ndvi"] / p95 if p95 > 1e-6 else df["ndvi"]

                assert index_col in df.columns, f"Index column {index_col} missing in {csv_path}"
                assert "lat" in df.columns and "long" in df.columns, f"Coordinates missing in {csv_path}"

                # Parse dates chronologically
                df["dt_parsed"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

                sample_dt, _ = self.catalog.get_sample_date(era, field_name)
                if sample_dt is not None:
                    df["dbs_calc"] = (sample_dt - df["dt_parsed"]).dt.days
                    df = df[(df["dbs_calc"] >= 0) & (df["dbs_calc"] <= 60)]
                elif "Days_Before_Sample" in df.columns:
                    df = df[(df["Days_Before_Sample"] >= 0) & (df["Days_Before_Sample"] <= 60)]

                unique_dates = df[["date", "dt_parsed"]].dropna().drop_duplicates().sort_values("dt_parsed")

                for _, d_row in unique_dates.iterrows():
                    raw_date = d_row["date"]
                    sub_df = df[df["date"] == raw_date]
                    if sample_dt is not None:
                        dbs_val = (sample_dt - d_row["dt_parsed"]).days
                    elif "Days_Before_Sample" in sub_df.columns:
                        dbs_val = sub_df["Days_Before_Sample"].iloc[0]
                    else:
                        dbs_val = None

                    if dbs_val is not None and not (0 <= dbs_val <= 60):
                        continue

                    try:
                        grid_z, bbox = CSVInterpolator.interpolate_field_date(
                            sub_df, poly_geom, index_col, grid_resolution=3.0
                        )
                        valid_pixels = grid_z[~np.isnan(grid_z)]
                        if len(valid_pixels) > 0:
                            formatted_date = d_row["dt_parsed"].strftime("%Y-%m-%d")
                            temporal_entries.append({
                                "date": formatted_date,
                                "dbs": int(dbs_val) if dbs_val is not None else None,
                                "raster": grid_z,
                                "bbox": bbox,
                                "source": "CSV Interpolated",
                                "mean": float(np.nanmean(valid_pixels)),
                                "pixel_count": int(len(valid_pixels)),
                            })
                    except Exception:
                        continue

        # Chronological sort
        temporal_entries.sort(key=lambda x: x["date"])
        return temporal_entries

    def plot_field(
        self,
        era: str,
        field_name: str,
        index_name: str = INDEX_NDVI,
        normalization_mode: str = "field_min_max",
        data_source: str = "auto",
        save_path: Optional[Union[str, Path]] = None,
    ) -> Figure:
        """
        Renders the 8-panel multi-temporal spatial heatmap change figure.

        Parameters
        ----------
        era : str
            Era selection (Historical, 2025, 2026).
        field_name : str
            Field identifier.
        index_name : str
            Index name ('NDVI', 'GNDVI', 'NDRE', 'Green/Red').
        normalization_mode : str
            'field_min_max' (locked across all dates) or 'fixed_scientific'.
        data_source : str
            'auto', 'raster_only', or 'csv_only'.
        save_path : Optional[Union[str, Path]]
            File path to save the 300 DPI figure.

        Returns
        -------
        Figure
            Matplotlib figure object.
        """
        prefer_raster = data_source in ["auto", "raster_only"]
        if data_source == "csv_only":
            prefer_raster = False

        temporal_series = self.get_field_temporal_series(
            era, field_name, index_name, prefer_raster=prefer_raster
        )

        total_available = len(temporal_series)
        if total_available > 8:
            sample_indices = np.linspace(0, total_available - 1, 8).round().astype(int)
            selected_indices = list(dict.fromkeys(sample_indices))
            if len(selected_indices) < 8 and total_available >= 8:
                selected_indices = list(range(8))
            selected_entries = [temporal_series[i] for i in selected_indices]
        else:
            selected_entries = temporal_series

        # Configure typography
        plt.rc("font", size=10)
        plt.rc("axes", titlesize=11, labelsize=10)
        plt.rc("xtick", labelsize=9)
        plt.rc("ytick", labelsize=9)

        fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=True, sharey=True)
        flat_axes = axes.flatten()

        poly_geom = self.catalog.get_polygon(field_name)
        sample_dt, window_start = self.catalog.get_sample_date(era, field_name)
        if sample_dt is not None and window_start is not None:
            period_info = (
                f"Sample Date: {sample_dt.strftime('%Y-%m-%d')} | "
                f"60d Window: {window_start.strftime('%Y-%m-%d')} to {sample_dt.strftime('%Y-%m-%d')}"
            )
        else:
            period_info = "Sample Date: Unspecified"

        if len(selected_entries) == 0:
            for ax in flat_axes:
                ax.axis("off")
            fig.suptitle(
                f"Field: {field_name} | Index: {index_name} | Era: {era}\n"
                f"{period_info}\n"
                f"[No observation data within the 60-day sampling window (0 <= DBS <= 60)]",
                fontsize=13,
                fontweight="bold",
                y=0.985,
            )
            plt.tight_layout()
            return fig

        # Determine color limits locked across all subplots
        if normalization_mode == "field_min_max":
            all_values = []
            for entry in selected_entries:
                arr = entry["raster"]
                valid = arr[~np.isnan(arr)]
                if len(valid) > 0:
                    all_values.extend(valid.tolist())

            if len(all_values) > 0:
                vmin = float(np.percentile(all_values, 1.0))
                vmax = float(np.percentile(all_values, 99.0))
                if vmax <= vmin:
                    vmax = vmin + 0.1
            else:
                vmin, vmax = 0.0, 1.0
        else:
            vmin, vmax = FIXED_SCALE_RANGES.get(index_name, (0.0, 1.0))
            if index_name not in FIXED_SCALE_RANGES:
                for k, v in FIXED_SCALE_RANGES.items():
                    if k.lower() == index_name.lower():
                        vmin, vmax = v
                        break

        im_ref = None

        # Plot each date chronologically
        for i in range(8):
            ax = flat_axes[i]
            if i < len(selected_entries):
                entry = selected_entries[i]
                raster_grid = entry["raster"]
                bbox = entry["bbox"]
                date_str = entry["date"]
                dbs_str = f" (DBS: {entry['dbs']}d)" if entry.get("dbs") is not None else ""

                minx, miny, maxx, maxy = bbox
                extent = [minx, maxx, miny, maxy]

                im = ax.imshow(
                    raster_grid,
                    cmap="RdYlGn",
                    vmin=vmin,
                    vmax=vmax,
                    extent=extent,
                    origin="upper",
                    aspect="equal",
                )
                im_ref = im

                # Overlay field boundary polygon outline
                if poly_geom is not None:
                    if poly_geom.geom_type == "Polygon":
                        geoms = [poly_geom]
                    else:
                        geoms = list(poly_geom.geoms)
                    for geom in geoms:
                        xe, ye = geom.exterior.xy
                        ax.plot(xe, ye, color="black", linewidth=1.2, linestyle="-", alpha=0.85)

                # Format tick coordinates cleanly without scientific offsets
                ax.ticklabel_format(style="plain", useOffset=False)

                # Annotate mean and sample size directly on canvas
                valid_pixels = raster_grid[~np.isnan(raster_grid)]
                mean_val = float(np.mean(valid_pixels)) if len(valid_pixels) > 0 else 0.0
                ax.text(
                    0.03,
                    0.05,
                    f"$\mu$={mean_val:.2f} | $n$={len(valid_pixels):,}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="gray"),
                )

                ax.set_title(f"T{i + 1}: {date_str}{dbs_str}", fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.4)
            else:
                ax.axis("off")

        # Set shared axis labels
        for ax in axes[1, :]:
            if ax.axison:
                ax.set_xlabel("UTM X (m, Zone 36N)")
                ax.ticklabel_format(style="plain", useOffset=False)
        for ax in axes[:, 0]:
            if ax.axison:
                ax.set_ylabel("UTM Y (m, Zone 36N)")
                ax.ticklabel_format(style="plain", useOffset=False)

        # Main title
        src_label = selected_entries[0]["source"] if selected_entries else "None"
        scale_label = (
            f"Field Min-Max [{vmin:.2f}, {vmax:.2f}]"
            if normalization_mode == "field_min_max"
            else f"Fixed Bounds [{vmin:.2f}, {vmax:.2f}]"
        )
        fig.suptitle(
            f"Field: {field_name} | Index: {index_name} | Era: {era}\n"
            f"{period_info}\n"
            f"Source: {src_label} | Scale: {scale_label} (RdYlGn)",
            fontsize=12,
            fontweight="bold",
            y=0.988,
        )

        plt.tight_layout(rect=[0, 0, 0.90, 0.93])

        # Unified vertical colorbar on the right
        if im_ref is not None:
            cbar_ax = fig.add_axes([0.915, 0.15, 0.015, 0.70])
            cbar: Colorbar = fig.colorbar(im_ref, cax=cbar_ax)
            cbar.set_label(f"{index_name} Value", fontsize=11, fontweight="bold")
            cbar_ax.tick_params(labelsize=9)

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig


def create_visualizer_gui(base_dir: Union[str, Path] = BASE_DIR) -> Any:
    """
    Constructs and returns an interactive ipywidgets GUI for Jupyter environments.

    Parameters
    ----------
    base_dir : Union[str, Path]
        Workspace root directory path.

    Returns
    -------
    ipywidgets.VBox
        Interactive GUI widget ready for display() in Jupyter.
    """
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    catalog = FieldCatalog(base_dir=base_dir)
    visualizer = MultiTemporalVisualizer(catalog=catalog)

    # Era Dropdown
    era_dropdown = widgets.Dropdown(
        options=SUPPORTED_ERAS,
        value=ERA_2025 if ERA_2025 in SUPPORTED_ERAS else SUPPORTED_ERAS[0],
        description="Era / Year:",
        style={"description_width": "120px"},
        layout=widgets.Layout(width="320px"),
    )

    # Field ID Dropdown (dynamically populated)
    initial_fields = catalog.era_fields.get(era_dropdown.value, [])
    field_dropdown = widgets.Dropdown(
        options=initial_fields,
        value=initial_fields[0] if initial_fields else None,
        description="Field ID:",
        style={"description_width": "120px"},
        layout=widgets.Layout(width="320px"),
    )

    # Index Dropdown
    index_dropdown = widgets.Dropdown(
        options=SUPPORTED_INDICES,
        value=INDEX_NDVI,
        description="Spectral Index:",
        style={"description_width": "120px"},
        layout=widgets.Layout(width="320px"),
    )

    # Normalization Dropdown
    norm_dropdown = widgets.Dropdown(
        options=[
            ("Field Min-Max (Locked Across Dates)", "field_min_max"),
            ("Fixed Scientific Bounds", "fixed_scientific"),
        ],
        value="field_min_max",
        description="Normalization:",
        style={"description_width": "120px"},
        layout=widgets.Layout(width="320px"),
    )

    # Data Source Dropdown
    source_dropdown = widgets.Dropdown(
        options=[
            ("Auto (GeoTIFF with CSV Fallback)", "auto"),
            ("Direct GeoTIFF Rasters Only", "raster_only"),
            ("Point/Pixel CSV Interpolation Only", "csv_only"),
        ],
        value="auto",
        description="Data Source:",
        style={"description_width": "120px"},
        layout=widgets.Layout(width="320px"),
    )

    # Output display area
    plot_output = widgets.Output()

    def update_field_options(*args: Any) -> None:
        """Updates the Field ID options when Era changes."""
        new_era = era_dropdown.value
        fields = catalog.era_fields.get(new_era, [])
        field_dropdown.options = fields
        if fields:
            field_dropdown.value = fields[0]
        else:
            field_dropdown.value = None

    era_dropdown.observe(update_field_options, names="value")

    def render_plot(*args: Any) -> None:
        """Renders the 8-panel plot in the output widget."""
        with plot_output:
            clear_output(wait=True)
            era_val = era_dropdown.value
            field_val = field_dropdown.value
            index_val = index_dropdown.value
            norm_val = norm_dropdown.value
            source_val = source_dropdown.value

            if not field_val:
                print("No field selected or available for this Era.")
                return

            fig = visualizer.plot_field(
                era=era_val,
                field_name=field_val,
                index_name=index_val,
                normalization_mode=norm_val,
                data_source=source_val,
            )
            plt.show()

    # Link all dropdowns to update the figure
    for widget in [field_dropdown, index_dropdown, norm_dropdown, source_dropdown]:
        widget.observe(render_plot, names="value")
    era_dropdown.observe(lambda change: render_plot(), names="value")

    # Initial plot rendering
    render_plot()

    # Layout container
    controls_row1 = widgets.HBox([era_dropdown, field_dropdown, index_dropdown])
    controls_row2 = widgets.HBox([norm_dropdown, source_dropdown])
    gui_container = widgets.VBox([
        widgets.HTML("<h3>🌱 Multi-Temporal Field Index Visualizer</h3>"),
        controls_row1,
        controls_row2,
        widgets.HTML("<hr style='margin: 8px 0;'>"),
        plot_output,
    ])

    return gui_container
