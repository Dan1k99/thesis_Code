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
from matplotlib.collections import PatchCollection, PolyCollection
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from scipy.interpolate import griddata
from shapely.geometry import MultiPolygon, Polygon, box

# Set fixed random seed for reproducibility
np.random.seed(42)

# Default base directory
BASE_DIR = Path(__file__).resolve().parent

# CRS Constants
CRS_UTM36N = "EPSG:32636"
CRS_WGS84 = "EPSG:4326"

# Pre-initialized coordinate transformer (WGS84 -> UTM Zone 36N)
_TRANSFORMER_WGS84_TO_UTM36N = pyproj.Transformer.from_crs(CRS_WGS84, CRS_UTM36N, always_xy=True)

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
INDEX_STRESS_COMPOSITE = "Stress_Composite"
SUPPORTED_INDICES = [
    INDEX_NDVI,
    INDEX_GNDVI,
    INDEX_GREEN_RED,
    INDEX_NDVI_NORM,
    INDEX_STRESS_COMPOSITE,
]

# Aleket Severity Color Palette (0: Green, 1: Orange, 2+3: Red)
ALEKET_SEVERITY_COLORS: Dict[str, Dict[str, str]] = {
    "0": {"fill": "#22c55e", "edge": "#14532d", "label": "Severity 0 (Healthy)"},
    "1": {"fill": "#f97316", "edge": "#7c2d12", "label": "Severity 1 (Mild)"},
    "2+3": {"fill": "#ef4444", "edge": "#7f1d1d", "label": "Severity 2+3 (Moderate/Severe)"},
}

# Fixed Scientific Scale Ranges
FIXED_SCALE_RANGES: Dict[str, Tuple[float, float]] = {
    INDEX_NDVI: (0.0, 0.9),
    INDEX_GNDVI: (0.0, 0.9),
    INDEX_NDRE: (0.0, 0.8),
    INDEX_GREEN_RED: (0.5, 2.5),
    INDEX_NDVI_NORM: (0.0, 1.0),
    INDEX_STRESS_COMPOSITE: (0.0, 1.0),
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
    "Kfar_sald_shaked_east_240725": ["Kfar_sald_shaked_east_240725_poly", "Kfar_svald_shaked_east_240725"],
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

# Excluded Outlier Satellite Scenes (Fields mapped to dates that suffer from unphysical drops or missing/partial captures)
EXCLUDED_OUTLIER_DATES: Dict[str, List[str]] = {
    "manara_160725": [
        "2025-06-01", "01/06/2025", "20250601",
        "2025-06-02", "02/06/2025", "20250602",
        "2025-06-30", "30/06/2025", "20250630",
    ],
    "sde_eliyahu_kemach_e": ["2011-05-29", "29/05/2011"],
    "maale_gilboa_makruz_2011": ["2011-05-29", "29/05/2011"],
    "sde_eliyahu_kemach_w_2012": ["2011-05-29", "29/05/2011"],
    "mesilot_mafrek_e_2011": ["2011-05-19", "2011-05-16", "19/05/2011", "16/05/2011"],
    "eden_gimel": ["2011-05-19", "2011-05-16", "19/05/2011", "16/05/2011"],
    "monitor_gdd714": ["2025-05-18", "2025-06-01", "18/05/2025", "01/06/2025"],
    "tz_airport_n_270526": ["2026-04-16", "16/04/2026"],
    "reem_damon_5": ["2011-05-27", "27/05/2011", "20110527"],
    "kfar_sald_shaked_east_240725": [
        "2025-06-01", "01/06/2025", "20250601",
        "2025-06-08", "2025-06-14", "08/06/2025", "14/06/2025", "20250608", "20250614"
    ],
    "gonen_maagar_220725": ["2025-06-30", "30/06/2025", "20250630"],
    "rimonim_100725": ["2025-05-29", "29/05/2025", "20250529"],
    "havat_gadash_25": ["2025-05-02", "02/05/2025", "20250502"],
    "havat_mataim_7.7.2025": ["2025-06-17", "17/06/2025", "20250617"],
    "sasa_7_3.8.25": ["2025-06-30", "30/06/2025", "20250630"],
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
        self.field_5band_csv_map: Dict[Tuple[str, str], Path] = {}
        self.field_stress_cache_map: Dict[Tuple[str, str], Path] = {}
        self.field_chips_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._era_raw_chips_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._csv_df_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._5band_df_cache: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._aleket_patches_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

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
                if key in FIELD_SAMPLE_DATES:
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

        # 4. Pre-normalized 5-band CSVs and persistent Stress Composite caches
        era_folder_map = {
            ERA_HISTORICAL: "historical",
            ERA_2025: "2025",
            ERA_2026: "2026",
        }
        stress_cache_dir = self.base_dir / "datasets" / "stress_composites_cache"
        for era, era_folder in era_folder_map.items():
            for dir_candidate in [
                self.base_dir / "datasets" / era_folder / "5_band",
                self.base_dir / f"pixel_temporal_datasets_long_{era_folder}_5bands",
            ]:
                if dir_candidate.exists():
                    for csv_file in dir_candidate.glob("*_pixel_5bands.csv"):
                        f_name = csv_file.stem.replace("_pixel_5bands", "").strip()
                        if (era, f_name) not in self.field_5band_csv_map:
                            self.field_5band_csv_map[(era, f_name)] = csv_file
            for f_name in self.era_fields[era]:
                cache_npz = stress_cache_dir / f"{era_folder}__{f_name}_stress.npz"
                if cache_npz.exists():
                    self.field_stress_cache_map[(era, f_name)] = cache_npz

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

    def _get_era_raw_chips(self, era: str) -> List[Dict[str, Any]]:
        """
        Lazily scans and caches GeoTIFF bounding boxes and dates once per era directory.

        Parameters
        ----------
        era : str
            Era selection (Historical, 2025, 2026).

        Returns
        -------
        List[Dict[str, Any]]
            List of dicts containing 'path', 'date', and 'box' (EPSG:32636).
        """
        if era in self._era_raw_chips_cache:
            return self._era_raw_chips_cache[era]

        chips_dir = None
        if era == ERA_HISTORICAL:
            chips_dir = self.base_dir / "data" / "raw_chips"
        elif era == ERA_2025:
            chips_dir = self.base_dir / "data" / "raw_chips_2025"
        elif era == ERA_2026:
            chips_dir = self.base_dir / "data" / "raw_chips_2026"

        if not chips_dir or not chips_dir.exists():
            self._era_raw_chips_cache[era] = []
            return []

        all_tifs = list(chips_dir.glob("*.tif"))
        has_clip_tifs = any("_clip.tif" in f.name for f in all_tifs)
        indexed_chips: List[Dict[str, Any]] = []

        for tif_file in all_tifs:
            filename = tif_file.name
            fname_lower = filename.lower()
            if "udm" in fname_lower or not ("analytic" in fname_lower or "_sr" in fname_lower):
                continue
            if has_clip_tifs and "_clip.tif" not in filename:
                continue

            match = re.search(r"(20\d{2}[-_]?\d{2}[-_]?\d{2})", filename)
            if not match:
                continue

            try:
                raw_date = match.group(1).replace("_", "-")
                if len(raw_date) == 8 and "-" not in raw_date:
                    date_str = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
                else:
                    date_str = pd.to_datetime(raw_date).strftime("%Y-%m-%d")

                with rasterio.open(tif_file) as src:
                    assert src.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {src.crs}"
                    chip_box = box(*src.bounds)
                    indexed_chips.append({
                        "path": tif_file,
                        "date": date_str,
                        "box": chip_box,
                    })
            except Exception:
                continue

        self._era_raw_chips_cache[era] = indexed_chips
        return indexed_chips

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
            era_chips = self._get_era_raw_chips(era)

            matched_chips: List[Dict[str, Any]] = []
            for chip_info in era_chips:
                chip_box = chip_info["box"]
                if poly_box.intersects(chip_box) and poly.intersects(chip_box):
                    matched_chips.append({
                        "path": chip_info["path"],
                        "date": chip_info["date"],
                    })

            self.field_chips_map[key] = matched_chips
            candidate_chips = matched_chips

        # Apply strict 60-day filter and exclude outlier scenes
        filtered_chips: List[Dict[str, Any]] = []
        field_norm_key = field_name.lower().replace(" ", "_")
        excluded_dates = []
        for ok, odates in EXCLUDED_OUTLIER_DATES.items():
            if ok in field_norm_key:
                excluded_dates.extend(odates)

        for chip in candidate_chips:
            chip_date_str = str(chip["date"]).strip()
            if any(ed in chip_date_str or chip_date_str in ed for ed in excluded_dates):
                continue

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

    def get_field_dataframe(self, era: str, field_name: str) -> Optional[pd.DataFrame]:
        """
        Loads, validates, projects, and caches the field's CSV DataFrame.

        Parameters
        ----------
        era : str
            Selected era.
        field_name : str
            Selected field identifier.

        Returns
        -------
        Optional[pd.DataFrame]
            Cached DataFrame with pre-computed 'dt_parsed', 'ndvi_norm', 'x_utm36n', and 'y_utm36n'.
        """
        csv_key = (era, field_name)
        if csv_key in self._csv_df_cache:
            return self._csv_df_cache[csv_key]

        csv_path = self.field_csv_map.get(csv_key)
        if not csv_path or not csv_path.exists():
            return None

        df = pd.read_csv(csv_path)

        # Tabular schema validation for Aleket_cnt when present
        if "Aleket_cnt" in df.columns:
            assert pd.api.types.is_numeric_dtype(df["Aleket_cnt"]), (
                f"Aleket_cnt must be numeric in {csv_path}"
            )
            valid_aleket = df["Aleket_cnt"].dropna()
            if len(valid_aleket) > 0:
                assert (valid_aleket % 1 == 0).all(), (
                    f"Aleket_cnt must contain integer values in {csv_path}"
                )
                assert valid_aleket.between(0, 15).all(), (
                    f"Aleket_cnt out of valid range [0, 15] in {csv_path}"
                )

        # Pre-compute P95-normalized NDVI if not already present
        if "ndvi_norm" not in df.columns and "ndvi" in df.columns:
            df["ndvi_norm"] = np.nan
            date_col = "date" if "date" in df.columns else ("image" if "image" in df.columns else None)
            if date_col:
                for _, grp in df.groupby(date_col):
                    valid_vals = grp["ndvi"].dropna()
                    if len(valid_vals) > 0:
                        p95 = float(np.percentile(valid_vals, 95))
                        df.loc[grp.index, "ndvi_norm"] = grp["ndvi"] / p95 if p95 > 1e-6 else grp["ndvi"]
            else:
                valid_vals = df["ndvi"].dropna()
                if len(valid_vals) > 0:
                    p95 = float(np.percentile(valid_vals, 95))
                    df["ndvi_norm"] = df["ndvi"] / p95 if p95 > 1e-6 else df["ndvi"]

        if "date" in df.columns:
            df["dt_parsed"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

        # Project coordinates from WGS84 (EPSG:4326) to metric UTM Zone 36N (EPSG:32636) once
        if "lat" in df.columns and "long" in df.columns:
            valid_coords = df["lat"].notna() & df["long"].notna()
            df["x_utm36n"] = np.nan
            df["y_utm36n"] = np.nan
            if valid_coords.any():
                lon_wgs84 = df.loc[valid_coords, "long"].values.astype(np.float64)
                lat_wgs84 = df.loc[valid_coords, "lat"].values.astype(np.float64)
                x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)
                df.loc[valid_coords, "x_utm36n"] = x_utm36n
                df.loc[valid_coords, "y_utm36n"] = y_utm36n

        self._csv_df_cache[csv_key] = df
        return df

    def get_field_5band_dataframe(self, era: str, field_name: str) -> Optional[pd.DataFrame]:
        """
        Loads, validates, projects, and caches the pre-normalized 5-band CSV DataFrame.

        Parameters
        ----------
        era : str
            Selected era.
        field_name : str
            Selected field identifier.

        Returns
        -------
        Optional[pd.DataFrame]
            Cached 5-band DataFrame containing pre-normalized band columns
            ('blue_norm'..'nir_norm' and 'blue_p95_norm'..'nir_p95_norm') and metric UTM coordinates.
        """
        csv_key = (era, field_name)
        if csv_key in self._5band_df_cache:
            return self._5band_df_cache[csv_key]

        csv_path = self.field_5band_csv_map.get(csv_key)
        if not csv_path or not csv_path.exists():
            return None

        df = pd.read_csv(csv_path)

        if "Aleket_cnt" in df.columns:
            assert pd.api.types.is_numeric_dtype(df["Aleket_cnt"]), (
                f"Aleket_cnt must be numeric in {csv_path}"
            )
            valid_aleket = df["Aleket_cnt"].dropna()
            if len(valid_aleket) > 0:
                assert (valid_aleket % 1 == 0).all(), (
                    f"Aleket_cnt must contain integer values in {csv_path}"
                )
                assert valid_aleket.between(0, 15).all(), (
                    f"Aleket_cnt out of valid range [0, 15] in {csv_path}"
                )

        if "date" in df.columns:
            df["dt_parsed"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

        if "lat" in df.columns and "long" in df.columns:
            valid_coords = df["lat"].notna() & df["long"].notna()
            df["x_utm36n"] = np.nan
            df["y_utm36n"] = np.nan
            if valid_coords.any():
                lon_wgs84 = df.loc[valid_coords, "long"].values.astype(np.float64)
                lat_wgs84 = df.loc[valid_coords, "lat"].values.astype(np.float64)
                x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)
                df.loc[valid_coords, "x_utm36n"] = x_utm36n
                df.loc[valid_coords, "y_utm36n"] = y_utm36n

        self._5band_df_cache[csv_key] = df
        return df

    def get_aleket_patches(self, era: str, field_name: str) -> List[Dict[str, Any]]:
        """
        Extracts 3x3 ground-truth Aleket severity patches projected in EPSG:32636.

        Maps severity values into 3 semantic categories:
        - '0': Green (Aleket_cnt == 0)
        - '1': Orange (Aleket_cnt == 1)
        - '2+3': Red (Aleket_cnt >= 2)

        Parameters
        ----------
        era : str
            Selected era.
        field_name : str
            Selected field identifier.

        Returns
        -------
        List[Dict[str, Any]]
            List of patch dicts with keys:
            'point_id', 'aleket_cnt', 'severity_group', 'minx', 'miny', 'width', 'height'.
        """
        cache_key = (era, field_name)
        if cache_key in self._aleket_patches_cache:
            return self._aleket_patches_cache[cache_key]

        if cache_key in self._csv_df_cache:
            df_sub = self._csv_df_cache[cache_key]
            if "Aleket_cnt" not in df_sub.columns:
                self._aleket_patches_cache[cache_key] = []
                return []
            sub = df_sub.dropna(subset=["Aleket_cnt", "x_utm36n", "y_utm36n"])
            if sub.empty:
                self._aleket_patches_cache[cache_key] = []
                return []
            if "Pixel_ID" in sub.columns and sub["Pixel_ID"].notna().any():
                sub_unique = sub.drop_duplicates(subset=["Pixel_ID"]).copy()
            elif "Point_ID" in sub.columns and sub["Point_ID"].notna().any():
                sub_unique = sub.drop_duplicates(subset=["Point_ID", "x_utm36n", "y_utm36n"]).copy()
            else:
                sub_unique = sub.drop_duplicates(subset=["x_utm36n", "y_utm36n"]).copy()
        else:
            csv_path = self.field_csv_map.get(cache_key)
            if not csv_path or not csv_path.exists():
                self._aleket_patches_cache[cache_key] = []
                return []

            target_cols = {"Pixel_ID", "Point_ID", "Aleket_cnt", "lat", "long"}
            df_light = pd.read_csv(csv_path, usecols=lambda c: c in target_cols)
            if "Aleket_cnt" not in df_light.columns or "lat" not in df_light.columns or "long" not in df_light.columns:
                self._aleket_patches_cache[cache_key] = []
                return []

            assert pd.api.types.is_numeric_dtype(df_light["Aleket_cnt"]), (
                f"Aleket_cnt must be numeric in {csv_path}"
            )
            sub = df_light.dropna(subset=["Aleket_cnt", "lat", "long"])
            if sub.empty:
                self._aleket_patches_cache[cache_key] = []
                return []

            valid_aleket = sub["Aleket_cnt"]
            assert (valid_aleket % 1 == 0).all(), f"Aleket_cnt must contain integer values in {csv_path}"
            assert valid_aleket.between(0, 15).all(), f"Aleket_cnt out of valid range [0, 15] in {csv_path}"

            if "Pixel_ID" in sub.columns and sub["Pixel_ID"].notna().any():
                sub_unique = sub.drop_duplicates(subset=["Pixel_ID"]).copy()
            elif "Point_ID" in sub.columns and sub["Point_ID"].notna().any():
                sub_unique = sub.drop_duplicates(subset=["Point_ID", "lat", "long"]).copy()
            else:
                sub_unique = sub.drop_duplicates(subset=["lat", "long"]).copy()

            lon_wgs84 = sub_unique["long"].values.astype(np.float64)
            lat_wgs84 = sub_unique["lat"].values.astype(np.float64)
            x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)
            sub_unique["x_utm36n"] = x_utm36n
            sub_unique["y_utm36n"] = y_utm36n

        # Determine native pixel size in meters (5m for Historical RapidEye, 3m for 2025/2026 PlanetScope)
        px_size = 5.0 if era == ERA_HISTORICAL else 3.0
        half_px = 0.5 * px_size
        half_patch_3x3 = 4.5  # 9m x 9m (3x3 3m patch) when only center coordinate is stored

        patches: List[Dict[str, Any]] = []

        if "Point_ID" in sub_unique.columns and sub_unique["Point_ID"].notna().any():
            grouped = sub_unique.groupby("Point_ID", sort=True)
        else:
            grouped = [(idx, row.to_frame().T) for idx, row in sub_unique.iterrows()]

        for pt_id, grp in grouped:
            aleket_val = int(round(float(grp["Aleket_cnt"].iloc[0])))
            if aleket_val <= 0:
                sev_group = "0"
            elif aleket_val == 1:
                sev_group = "1"
            else:
                sev_group = "2+3"

            xs = grp["x_utm36n"].values.astype(np.float64)
            ys = grp["y_utm36n"].values.astype(np.float64)

            if len(xs) > 1:
                # Group already contains the 3x3 window pixel centroids; expand by half a pixel to cover full pixel cells
                minx = float(xs.min()) - half_px
                maxx = float(xs.max()) + half_px
                miny = float(ys.min()) - half_px
                maxy = float(ys.max()) + half_px
            else:
                # Single center point stored per Point_ID; expand by 1.5 * px_size to form a 3x3 pixel patch
                cx, cy = float(xs[0]), float(ys[0])
                minx = cx - half_patch_3x3
                maxx = cx + half_patch_3x3
                miny = cy - half_patch_3x3
                maxy = cy + half_patch_3x3

            patches.append({
                "point_id": pt_id,
                "aleket_cnt": aleket_val,
                "severity_group": sev_group,
                "minx": minx,
                "miny": miny,
                "width": maxx - minx,
                "height": maxy - miny,
            })

        self._aleket_patches_cache[cache_key] = patches
        return patches


class RasterLoader:
    """Handles multi-spectral GeoTIFF reading, masking, and spectral index calculations."""

    _masked_raster_cache: Dict[
        Tuple[str, bytes], Tuple[np.ndarray, int, Tuple[float, float, float, float]]
    ] = {}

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
            Index to compute ('NDVI', 'GNDVI', 'NDRE', 'Green/Red', 'NDVI_norm').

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
        if idx_lower in ("stress_composite", "stress composite"):
            out_rgb = np.full((data.shape[1], data.shape[2], 3), np.nan, dtype=np.float32)
            valid = (red > 0) & (green > 0) & (blue > 0) & valid_pixel_mask
            if not valid.any():
                return out_rgb
            for c_idx, band_arr in enumerate((red, green, blue)):
                v_vals = band_arr[valid]
                p1 = float(np.percentile(v_vals, 1.0))
                p99 = float(np.percentile(v_vals, 99.0))
                if p99 <= p1:
                    p99 = p1 + 1e-6
                out_rgb[valid, c_idx] = np.clip((band_arr[valid] - p1) / (p99 - p1), 0.0, 1.0)
            return out_rgb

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
        Opens a GeoTIFF chip with rasterio, masks to the field polygon (cached in memory),
        and computes the requested spectral index.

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
        cache_key = (str(chip_path), poly_geom_32636.wkb)
        if cache_key in cls._masked_raster_cache:
            out_image, band_count, bbox = cls._masked_raster_cache[cache_key]
        else:
            with rasterio.open(chip_path) as src:
                assert src.crs.to_epsg() == 32636, f"Expected raster CRS EPSG:32636, got {src.crs}"
                out_image, out_transform = rasterio.mask.mask(
                    src, [poly_geom_32636], crop=True, nodata=0, all_touched=True
                )
                band_count = src.count

            _, height, width = out_image.shape
            minx, maxy = out_transform * (0, 0)
            maxx, miny = out_transform * (width, height)
            bbox = (float(minx), float(miny), float(maxx), float(maxy))

            if len(cls._masked_raster_cache) >= 512:
                cls._masked_raster_cache.clear()
            cls._masked_raster_cache[cache_key] = (out_image, band_count, bbox)

        index_array = cls.calculate_index(out_image, band_count, index_name)
        return index_array, bbox


class CSVInterpolator:
    """Fallback engine interpolating point/pixel CSV tables onto a regular spatial grid."""

    _poly_grid_mask_cache: Dict[
        Tuple[bytes, float, float, float, float, int, int], np.ndarray
    ] = {}

    @classmethod
    def interpolate_field_date(
        cls,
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

        values = sub[index_col].values.astype(np.float64)

        if "x_utm36n" in sub.columns and "y_utm36n" in sub.columns and sub["x_utm36n"].notna().all():
            x_utm36n = sub["x_utm36n"].values.astype(np.float64)
            y_utm36n = sub["y_utm36n"].values.astype(np.float64)
        else:
            lat_wgs84 = sub["lat"].values.astype(np.float64)
            lon_wgs84 = sub["long"].values.astype(np.float64)
            x_utm36n, y_utm36n = _TRANSFORMER_WGS84_TO_UTM36N.transform(lon_wgs84, lat_wgs84)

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

        # Mask points outside field polygon using vectorized shapely.contains_xy (cached per polygon)
        if poly_geom_32636 is not None:
            mask_key = (poly_geom_32636.wkb, float(minx), float(miny), float(maxx), float(maxy), nx, ny)
            if mask_key in cls._poly_grid_mask_cache:
                inside = cls._poly_grid_mask_cache[mask_key]
            else:
                inside = shapely.contains_xy(poly_geom_32636, grid_x, grid_y)
                cls._poly_grid_mask_cache[mask_key] = inside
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
        self._series_cache: Dict[Tuple[str, str, str, bool], List[Dict[str, Any]]] = {}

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
        Extracts multi-temporal 2D spatial raster grids for the selected field (cached in memory).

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
            'date', 'dbs', 'raster', 'bbox', 'source', 'mean', 'pixel_count'.
        """
        series_key = (era, field_name, index_name, prefer_raster)
        if series_key in self._series_cache:
            return self._series_cache[series_key]

        poly_geom = self.catalog.get_polygon(field_name)
        temporal_entries: List[Dict[str, Any]] = []
        is_stress_composite = index_name.lower() in ("stress_composite", "stress composite")

        if is_stress_composite:
            # 1. Load pre-computed normalized 3-channel Stress Composite cache from disk (created once)
            cache_path = self.catalog.field_stress_cache_map.get((era, field_name))
            if cache_path is None:
                era_folder = "historical" if era == ERA_HISTORICAL else era
                cand = (
                    self.catalog.base_dir
                    / "datasets"
                    / "stress_composites_cache"
                    / f"{era_folder}__{field_name}_stress.npz"
                )
                if cand.exists():
                    cache_path = cand
                    self.catalog.field_stress_cache_map[(era, field_name)] = cand

            if cache_path is not None and cache_path.exists():
                with np.load(cache_path, allow_pickle=True) as data:
                    n_raster = int(data["n_raster"])
                    n_csv = int(data["n_csv"])
                    use_prefix = "r" if (prefer_raster and n_raster > 0) else "c"
                    count = n_raster if use_prefix == "r" else n_csv
                    if count == 0 and n_raster > 0:
                        use_prefix = "r"
                        count = n_raster
                    elif count == 0 and n_csv > 0:
                        use_prefix = "c"
                        count = n_csv

                    for idx in range(count):
                        d_str = str(data[f"{use_prefix}_{idx}_date"])
                        dbs_raw = int(data[f"{use_prefix}_{idx}_dbs"])
                        rgb_mm = data[f"{use_prefix}_{idx}_mm"].astype(np.float32)
                        rgb_p95 = data[f"{use_prefix}_{idx}_p95"].astype(np.float32)
                        bbox_arr = data[f"{use_prefix}_{idx}_bbox"]
                        bbox_tuple = (
                            float(bbox_arr[0]),
                            float(bbox_arr[1]),
                            float(bbox_arr[2]),
                            float(bbox_arr[3]),
                        )
                        src_str = str(data[f"{use_prefix}_{idx}_source"])
                        mean_val = float(data[f"{use_prefix}_{idx}_mean"])
                        n_px = int(data[f"{use_prefix}_{idx}_n"])
                        temporal_entries.append({
                            "date": d_str,
                            "dbs": None if dbs_raw < 0 else dbs_raw,
                            "raster": rgb_mm,
                            "rgb_minmax": rgb_mm,
                            "rgb_p95": rgb_p95,
                            "bbox": bbox_tuple,
                            "source": src_str,
                            "mean": mean_val,
                            "pixel_count": n_px,
                        })

            # 2. Fallback to pre-normalized 5-band CSV columns if cache file is not yet built
            if len(temporal_entries) == 0:
                df_5b = self.catalog.get_field_5band_dataframe(era, field_name)
                if df_5b is not None and {"red_norm", "green_norm", "blue_norm"}.issubset(df_5b.columns):
                    sample_dt, _ = self.catalog.get_sample_date(era, field_name)
                    if sample_dt is not None and "dt_parsed" in df_5b.columns:
                        dbs_series = (sample_dt - df_5b["dt_parsed"]).dt.days
                        df_filtered = df_5b[(dbs_series >= 0) & (dbs_series <= 60)]
                    elif "Days_Before_Sample" in df_5b.columns:
                        df_filtered = df_5b[(df_5b["Days_Before_Sample"] >= 0) & (df_5b["Days_Before_Sample"] <= 60)]
                    else:
                        df_filtered = df_5b

                    field_norm_key = field_name.lower().replace(" ", "_")
                    excluded_dates: List[str] = []
                    for ok, odates in EXCLUDED_OUTLIER_DATES.items():
                        if ok in field_norm_key:
                            excluded_dates.extend(odates)

                    unique_dates = (
                        df_filtered[["date", "dt_parsed"]]
                        .dropna()
                        .drop_duplicates()
                        .sort_values("dt_parsed")
                    )
                    for _, d_row in unique_dates.iterrows():
                        raw_date = str(d_row["date"]).strip()
                        dt_str = d_row["dt_parsed"].strftime("%Y-%m-%d") if pd.notnull(d_row["dt_parsed"]) else ""
                        if any(ed in raw_date or raw_date in ed or (dt_str and ed in dt_str) for ed in excluded_dates):
                            continue
                        sub_df = df_filtered[df_filtered["date"] == d_row["date"]]
                        dbs_val = (
                            int((sample_dt - d_row["dt_parsed"]).days)
                            if sample_dt is not None
                            else (int(sub_df["Days_Before_Sample"].iloc[0]) if "Days_Before_Sample" in sub_df.columns else None)
                        )
                        if dbs_val is not None and not (0 <= dbs_val <= 60):
                            continue
                        try:
                            r_grid, bbox = CSVInterpolator.interpolate_field_date(sub_df, poly_geom, "red_norm", 3.0)
                            g_grid, _ = CSVInterpolator.interpolate_field_date(sub_df, poly_geom, "green_norm", 3.0)
                            b_grid, _ = CSVInterpolator.interpolate_field_date(sub_df, poly_geom, "blue_norm", 3.0)
                            rgb_mm = np.clip(np.dstack([r_grid, g_grid, b_grid]), 0.0, 1.0).astype(np.float32)
                            valid_2d = ~np.isnan(r_grid) & ~np.isnan(g_grid) & ~np.isnan(b_grid)
                            rgb_mm[~valid_2d] = np.nan
                            if valid_2d.any():
                                temporal_entries.append({
                                    "date": dt_str,
                                    "dbs": dbs_val,
                                    "raster": rgb_mm,
                                    "rgb_minmax": rgb_mm,
                                    "rgb_p95": rgb_mm,
                                    "bbox": bbox,
                                    "source": "5-Band CSV Normalized",
                                    "mean": float(np.nanmean(rgb_mm[valid_2d])),
                                    "pixel_count": int(valid_2d.sum()),
                                })
                        except Exception:
                            continue

            temporal_entries.sort(key=lambda x: x["date"])
            if len(self._series_cache) >= 128:
                self._series_cache.clear()
            self._series_cache[series_key] = temporal_entries
            return temporal_entries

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
            df = self.catalog.get_field_dataframe(era, field_name)
            if df is not None:
                index_col = self._map_index_name_to_col(index_name)
                assert index_col in df.columns, f"Index column {index_col} missing for {field_name}"
                assert "lat" in df.columns and "long" in df.columns, f"Coordinates missing for {field_name}"

                sample_dt, _ = self.catalog.get_sample_date(era, field_name)
                if sample_dt is not None and "dt_parsed" in df.columns:
                    dbs_series = (sample_dt - df["dt_parsed"]).dt.days
                    df_filtered = df[(dbs_series >= 0) & (dbs_series <= 60)]
                elif "Days_Before_Sample" in df.columns:
                    df_filtered = df[(df["Days_Before_Sample"] >= 0) & (df["Days_Before_Sample"] <= 60)]
                else:
                    df_filtered = df

                field_norm_key = field_name.lower().replace(" ", "_")
                excluded_dates = []
                for ok, odates in EXCLUDED_OUTLIER_DATES.items():
                    if ok in field_norm_key:
                        excluded_dates.extend(odates)

                unique_dates = (
                    df_filtered[["date", "dt_parsed"]]
                    .dropna()
                    .drop_duplicates()
                    .sort_values("dt_parsed")
                )

                for _, d_row in unique_dates.iterrows():
                    raw_date = str(d_row["date"]).strip()
                    dt_str = d_row["dt_parsed"].strftime("%Y-%m-%d") if pd.notnull(d_row["dt_parsed"]) else ""
                    if any(ed in raw_date or raw_date in ed or (dt_str and ed in dt_str) for ed in excluded_dates):
                        continue

                    sub_df = df_filtered[df_filtered["date"] == d_row["date"]]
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
        if len(self._series_cache) >= 128:
            self._series_cache.clear()
        self._series_cache[series_key] = temporal_entries
        return temporal_entries

    def plot_field(
        self,
        era: str,
        field_name: str,
        index_name: str = INDEX_NDVI,
        normalization_mode: str = "field_min_max",
        data_source: str = "auto",
        show_aleket: bool = False,
        save_path: Optional[Union[str, Path]] = None,
    ) -> Figure:
        """
        Renders the multi-temporal spatial heatmap change figure, optionally overlaying
        ground-truth 3x3 Aleket severity patches.

        Parameters
        ----------
        era : str
            Era selection (Historical, 2025, 2026).
        field_name : str
            Field identifier.
        index_name : str
            Index name ('NDVI', 'GNDVI', 'Green/Red', 'NDVI_norm').
        normalization_mode : str
            'field_min_max' (locked across all dates) or 'fixed_scientific'.
        data_source : str
            'auto', 'raster_only', or 'csv_only'.
        show_aleket : bool
            If True, overlays 3x3 Aleket severity patches (Green=0, Orange=1, Red=2+3).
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
        selected_entries = temporal_series

        # Configure typography
        plt.rc("font", size=10)
        plt.rc("axes", titlesize=11, labelsize=10)
        plt.rc("xtick", labelsize=9)
        plt.rc("ytick", labelsize=9)

        poly_geom = self.catalog.get_polygon(field_name)
        sample_dt, window_start = self.catalog.get_sample_date(era, field_name)
        if sample_dt is not None and window_start is not None:
            period_info = (
                f"Sample Date: {sample_dt.strftime('%Y-%m-%d')} | "
                f"60d Window: {window_start.strftime('%Y-%m-%d')} to {sample_dt.strftime('%Y-%m-%d')}"
            )
        else:
            period_info = "Sample Date: Unspecified"

        if total_available == 0:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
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

        # Determine dynamic grid dimensions to show ALL available scenes
        ncols = 4 if total_available >= 4 else total_available
        ncols = max(1, ncols)
        nrows = int(np.ceil(total_available / ncols))

        fig_width = max(11.0, ncols * 4.0)
        fig_height = max(4.5, nrows * 3.6)

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(fig_width, fig_height), sharex=True, sharey=True, squeeze=False
        )
        flat_axes = axes.flatten()

        is_stress_composite = index_name.lower() in ("stress_composite", "stress composite")

        # Determine color limits locked across all subplots
        if is_stress_composite:
            vmin, vmax = 0.0, 1.0
        elif normalization_mode == "field_min_max":
            valid_arrays = [
                entry["raster"][~np.isnan(entry["raster"])]
                for entry in selected_entries
                if entry["raster"] is not None
            ]
            valid_arrays = [v for v in valid_arrays if len(v) > 0]
            if len(valid_arrays) > 0:
                all_values = np.concatenate(valid_arrays)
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

        # Pre-fetch Aleket 3x3 patches and pre-build polygon vertex arrays once
        aleket_patches = self.catalog.get_aleket_patches(era, field_name) if show_aleket else []
        sev_counts = {"0": 0, "1": 0, "2+3": 0}
        aleket_verts_by_sev: Dict[str, List[List[Tuple[float, float]]]] = {"0": [], "1": [], "2+3": []}
        for p in aleket_patches:
            sg = p["severity_group"]
            sev_counts[sg] = sev_counts.get(sg, 0) + 1
            x0, y0 = p["minx"], p["miny"]
            x1, y1 = x0 + p["width"], y0 + p["height"]
            aleket_verts_by_sev[sg].append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

        # Pre-Extract polygon exterior coordinates once
        poly_lines: List[Tuple[ Any, Any ]] = []
        if poly_geom is not None:
            geoms = [poly_geom] if poly_geom.geom_type == "Polygon" else list(poly_geom.geoms)
            for geom in geoms:
                xe, ye = geom.exterior.xy
                poly_lines.append((xe, ye))

        im_ref = None

        # Plot each date chronologically across all available slots
        total_slots = nrows * ncols
        for i in range(total_slots):
            ax = flat_axes[i]
            if i < total_available:
                entry = selected_entries[i]
                raster_grid = entry["raster"]
                bbox = entry["bbox"]
                date_str = entry["date"]
                dbs_str = f" (DBS: {entry['dbs']}d)" if entry.get("dbs") is not None else ""

                minx, miny, maxx, maxy = bbox
                extent = [minx, maxx, miny, maxy]

                if is_stress_composite and raster_grid.ndim == 3:
                    rgb_src = (
                        entry.get("rgb_minmax", raster_grid)
                        if normalization_mode == "field_min_max"
                        else entry.get("rgb_p95", raster_grid)
                    )
                    h_px, w_px, _ = rgb_src.shape
                    rgba_img = np.ones((h_px, w_px, 4), dtype=np.float32)
                    valid_2d = ~np.isnan(rgb_src[:, :, 0])
                    rgba_img[:, :, :3] = np.where(
                        np.isnan(rgb_src), 1.0, np.clip(rgb_src, 0.0, 1.0)
                    )
                    rgba_img[:, :, 3] = np.where(valid_2d, 1.0, 0.0)
                    ax.imshow(
                        rgba_img,
                        extent=extent,
                        origin="upper",
                        aspect="equal",
                    )
                else:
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
                for xe, ye in poly_lines:
                    ax.plot(
                        xe, ye, color="black", linewidth=1.2, linestyle="-", alpha=0.85,
                        scalex=False, scaley=False,
                    )

                # Overlay 3x3 Aleket severity patches grouped by severity (0=Green, 1=Orange, 2+3=Red)
                if show_aleket and len(aleket_patches) > 0:
                    for sev_key in ("0", "1", "2+3"):
                        verts = aleket_verts_by_sev[sev_key]
                        if verts:
                            style = ALEKET_SEVERITY_COLORS[sev_key]
                            pc = PolyCollection(
                                verts,
                                facecolors=style["fill"],
                                edgecolors=style["edge"],
                                linewidths=1.1,
                                alpha=0.68,
                                zorder=4,
                            )
                            ax.add_collection(pc, autolim=False)

                # Annotate mean and sample size directly on canvas
                mean_val = float(entry.get("mean", 0.0))
                n_pixels = int(entry.get("pixel_count", 0))
                ax.text(
                    0.03,
                    0.05,
                    f"μ={mean_val:.2f} | n={n_pixels:,}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="gray"),
                    zorder=5,
                )

                ax.set_title(f"T{i + 1}: {date_str}{dbs_str}", fontweight="bold")
                ax.grid(True, linestyle=":", alpha=0.4)
            else:
                ax.axis("off")

        # Format shared tick coordinates cleanly without scientific offsets once
        flat_axes[0].ticklabel_format(style="plain", useOffset=False)
        if selected_entries:
            b0 = selected_entries[0]["bbox"]
            bw = b0[2] - b0[0]
            bh = b0[3] - b0[1]
            if bh > 0 and (bw / bh) < 0.65:
                flat_axes[0].xaxis.set_major_locator(plt.MaxNLocator(nbins=2))

        # Set shared axis labels on visible outer axes
        for col_idx in range(ncols):
            for row_idx in range(nrows - 1, -1, -1):
                ax = axes[row_idx, col_idx]
                if ax.axison:
                    ax.set_xlabel("UTM X (m, Zone 36N)")
                    break

        for row_idx in range(nrows):
            ax = axes[row_idx, 0]
            if ax.axison:
                ax.set_ylabel("UTM Y (m, Zone 36N)")

        # Main title & Aleket legend positioned in consistent physical inches from top
        src_label = selected_entries[0]["source"] if selected_entries else "None"
        if is_stress_composite:
            index_display = "Stress Composite — True-Color RGB (R=Red, G=Green, B=Blue)"
            scale_label = (
                "Per-Band Field Min-Max [P1, P99] → [0, 1] (RGB)"
                if normalization_mode == "field_min_max"
                else "Per-Date P95 + [P1, P99] → [0, 1] (RGB)"
            )
        else:
            index_display = index_name
            scale_label = (
                f"Field Min-Max [{vmin:.2f}, {vmax:.2f}] (RdYlGn)"
                if normalization_mode == "field_min_max"
                else f"Fixed Bounds [{vmin:.2f}, {vmax:.2f}] (RdYlGn)"
            )

        has_aleket_legend = show_aleket and len(aleket_patches) > 0
        title_y = 1.0 - (0.08 / fig_height)
        suptitle_h_frac = 0.72 / fig_height
        legend_y = title_y - suptitle_h_frac
        legend_h_frac = (0.42 / fig_height) if has_aleket_legend else 0.0
        top_rect = max(0.55, legend_y - legend_h_frac)

        fig.suptitle(
            f"Field: {field_name} | Index: {index_display} | Era: {era}\n"
            f"{period_info}\n"
            f"Source: {src_label} | Scale: {scale_label} | Total Scenes: {total_available}",
            fontsize=11.5,
            fontweight="bold",
            y=title_y,
        )

        if has_aleket_legend:
            legend_handles = [
                Patch(
                    facecolor=ALEKET_SEVERITY_COLORS["0"]["fill"],
                    edgecolor=ALEKET_SEVERITY_COLORS["0"]["edge"],
                    label=f"Severity 0: Green (n={sev_counts['0']})",
                ),
                Patch(
                    facecolor=ALEKET_SEVERITY_COLORS["1"]["fill"],
                    edgecolor=ALEKET_SEVERITY_COLORS["1"]["edge"],
                    label=f"Severity 1: Orange (n={sev_counts['1']})",
                ),
                Patch(
                    facecolor=ALEKET_SEVERITY_COLORS["2+3"]["fill"],
                    edgecolor=ALEKET_SEVERITY_COLORS["2+3"]["edge"],
                    label=f"Severity 2+3: Red (n={sev_counts['2+3']})",
                ),
            ]
            fig.legend(
                handles=legend_handles,
                title=f"Ground-Truth Aleket 3×3 Patches (Total n={len(aleket_patches)})",
                title_fontsize=9.5,
                loc="upper center",
                bbox_to_anchor=(0.45, legend_y + (0.04 / fig_height)),
                ncol=3,
                frameon=True,
                facecolor="white",
                edgecolor="gray",
                fontsize=9.0,
            )

        plt.tight_layout(rect=[0, 0, 0.89, top_rect])

        # Unified vertical colorbar or 3-channel Stress Composite key on the right
        if is_stress_composite:
            key_ax = fig.add_axes([0.895, 0.22, 0.095, 0.52])
            key_ax.axis("off")
            ch_handles = [
                Patch(facecolor="#ef4444", edgecolor="#7f1d1d", label="R: Red Band (Norm)"),
                Patch(facecolor="#22c55e", edgecolor="#14532d", label="G: Green Band (Norm)"),
                Patch(facecolor="#3b82f6", edgecolor="#1e3a8a", label="B: Blue Band (Norm)"),
                Patch(facecolor="#16a34a", edgecolor="#14532d", label="Green: Healthy Canopy"),
                Patch(facecolor="#b45309", edgecolor="#78350f", label="Brown/Tan: Soil / Stress"),
            ]
            key_ax.legend(
                handles=ch_handles,
                title="True-Color RGB\n(Normalized [0, 1])",
                title_fontsize=8.5,
                loc="center",
                frameon=True,
                facecolor="white",
                edgecolor="gray",
                fontsize=8.0,
            )
        elif im_ref is not None:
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

    # Index Dropdown (NDVI, GNDVI, Green/Red, NDVI_norm)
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

    # Show Aleket Patches Toggle Button
    aleket_toggle = widgets.ToggleButton(
        value=False,
        description="Show Aleket Patches (3×3)",
        button_style="warning",
        tooltip="Overlay 3x3 Aleket severity patches (Green=0, Orange=1, Red=2+3)",
        icon="th",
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
            show_aleket_val = bool(aleket_toggle.value)

            if not field_val:
                print("No field selected or available for this Era.")
                return

            fig = visualizer.plot_field(
                era=era_val,
                field_name=field_val,
                index_name=index_val,
                normalization_mode=norm_val,
                data_source=source_val,
                show_aleket=show_aleket_val,
            )
            plt.show()

    # Link all controls to update the figure
    for widget in [field_dropdown, index_dropdown, norm_dropdown, source_dropdown, aleket_toggle]:
        widget.observe(render_plot, names="value")
    era_dropdown.observe(lambda change: render_plot(), names="value")

    # Initial plot rendering
    render_plot()

    # Layout container
    controls_row1 = widgets.HBox([era_dropdown, field_dropdown, index_dropdown])
    controls_row2 = widgets.HBox([norm_dropdown, source_dropdown, aleket_toggle])
    gui_container = widgets.VBox([
        widgets.HTML("<h3>🌱 Multi-Temporal Field Index Visualizer</h3>"),
        controls_row1,
        controls_row2,
        widgets.HTML("<hr style='margin: 8px 0;'>"),
        plot_output,
    ])

    return gui_container
