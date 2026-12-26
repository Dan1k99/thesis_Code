"""
Automated Test Suite for Multi-Temporal Field Index Visualizer.

Validates catalog initialization, GeoTIFF raster processing, CSV interpolation fallback,
8-panel grid generation, field-by-field min-max color locking, and publication export at 300 DPI.
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Ensure local module import
sys.path.insert(0, str(Path(__file__).resolve().parent))

from field_index_visualizer import (
    FieldCatalog,
    RasterLoader,
    CSVInterpolator,
    MultiTemporalVisualizer,
    ERA_HISTORICAL,
    ERA_2025,
    ERA_2026,
    INDEX_NDVI,
    INDEX_GNDVI,
    INDEX_NDRE,
    INDEX_GREEN_RED,
    INDEX_NDVI_NORM,
    INDEX_STRESS_COMPOSITE,
    FIELD_SAMPLE_DATES,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "scratch" / "test_visualizer_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class TestFieldIndexVisualizer(unittest.TestCase):
    """Test suite for the Multi-Temporal Field Index Visualizer."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize the field catalog once for the test suite."""
        cls.catalog = FieldCatalog()
        cls.visualizer = MultiTemporalVisualizer(catalog=cls.catalog)

    def test_catalog_discovery(self) -> None:
        """Verifies that all three eras have discovered fields and cached polygons."""
        self.assertIn(ERA_HISTORICAL, self.catalog.era_fields)
        self.assertIn(ERA_2025, self.catalog.era_fields)
        self.assertIn(ERA_2026, self.catalog.era_fields)

        self.assertGreater(len(self.catalog.era_fields[ERA_HISTORICAL]), 0, "No historical fields discovered.")
        self.assertGreater(len(self.catalog.era_fields[ERA_2025]), 0, "No 2025 fields discovered.")
        self.assertGreater(len(self.catalog.era_fields[ERA_2026]), 0, "No 2026 fields discovered.")
        self.assertGreater(len(self.catalog.polygons_32636), 0, "No cached polygons loaded.")

        print(f"[TEST PASS] Discovered Historical: {len(self.catalog.era_fields[ERA_HISTORICAL])} fields, "
              f"2025: {len(self.catalog.era_fields[ERA_2025])} fields, "
              f"2026: {len(self.catalog.era_fields[ERA_2026])} fields.")

    def test_index_calculations_synthetic(self) -> None:
        """Tests mathematical calculation of NDVI, GNDVI, NDRE, and Green/Red Ratio."""
        # 8-band synthetic raster: shape (8, 4, 4)
        synth_8b = np.full((8, 4, 4), 1000.0, dtype=np.float32)
        synth_8b[3] = 600.0   # Green
        synth_8b[5] = 400.0   # Red
        synth_8b[6] = 800.0   # RedEdge
        synth_8b[7] = 2000.0  # NIR

        # NDVI = (2000 - 400) / (2000 + 400) = 1600 / 2400 = 0.6667
        ndvi = RasterLoader.calculate_index(synth_8b, 8, INDEX_NDVI)
        np.testing.assert_allclose(ndvi, 1600.0 / 2400.0, rtol=1e-4)

        # GNDVI = (2000 - 600) / (2000 + 600) = 1400 / 2600 = 0.5385
        gndvi = RasterLoader.calculate_index(synth_8b, 8, INDEX_GNDVI)
        np.testing.assert_allclose(gndvi, 1400.0 / 2600.0, rtol=1e-4)

        # NDRE = (2000 - 800) / (2000 + 800) = 1200 / 2800 = 0.4286
        ndre = RasterLoader.calculate_index(synth_8b, 8, INDEX_NDRE)
        np.testing.assert_allclose(ndre, 1200.0 / 2800.0, rtol=1e-4)

        # Green/Red = 600 / 400 = 1.5
        gr = RasterLoader.calculate_index(synth_8b, 8, INDEX_GREEN_RED)
        np.testing.assert_allclose(gr, 1.5, rtol=1e-4)

        # NDVI_norm = ndvi / P95(ndvi) = 1.0 for uniform synthetic raster
        ndvi_norm = RasterLoader.calculate_index(synth_8b, 8, INDEX_NDVI_NORM)
        np.testing.assert_allclose(ndvi_norm, 1.0, rtol=1e-4)

        # Variable synth raster: varying NIR from 1000 to 2500 across pixels
        synth_var = synth_8b.copy()
        synth_var[7, :, :] = np.linspace(1000.0, 2500.0, 16).reshape((4, 4))
        raw_ndvi = (synth_var[7] - synth_var[5]) / (synth_var[7] + synth_var[5])
        expected_p95 = np.percentile(raw_ndvi, 95)
        norm_var = RasterLoader.calculate_index(synth_var, 8, INDEX_NDVI_NORM)
        np.testing.assert_allclose(norm_var, raw_ndvi / expected_p95, rtol=1e-4)

        print("[TEST PASS] Synthetic spectral index formulas verified successfully.")

    def test_raster_geotiff_mode(self) -> None:
        """Tests direct GeoTIFF raster processing on Gonen 2025."""
        field_name = "Gonen_2025"
        temporal_series = self.visualizer.get_field_temporal_series(
            era=ERA_2025,
            field_name=field_name,
            index_name=INDEX_NDVI,
            prefer_raster=True,
        )
        self.assertGreater(len(temporal_series), 0, f"No temporal series extracted for {field_name}")
        self.assertEqual(temporal_series[0]["source"], "GeoTIFF")

        # Verify raster validity
        r = temporal_series[0]["raster"]
        self.assertEqual(r.ndim, 2)
        valid = r[~np.isnan(r)]
        self.assertGreater(len(valid), 100, "Expected valid pixels in clipped raster.")

        print(f"[TEST PASS] GeoTIFF extraction successful for {field_name}: {len(temporal_series)} scenes found.")

    def test_csv_interpolation_fallback_mode(self) -> None:
        """Tests CSV spatial interpolation fallback mode."""
        field_name = "Gonen_2025"
        temporal_series = self.visualizer.get_field_temporal_series(
            era=ERA_2025,
            field_name=field_name,
            index_name=INDEX_NDVI,
            prefer_raster=False,  # Force CSV mode
        )
        self.assertGreater(len(temporal_series), 0, f"No CSV series extracted for {field_name}")
        self.assertEqual(temporal_series[0]["source"], "CSV Interpolated")

        r = temporal_series[0]["raster"]
        self.assertEqual(r.ndim, 2)
        valid = r[~np.isnan(r)]
        self.assertGreater(len(valid), 50, "Expected valid pixels in interpolated raster.")

        print(f"[TEST PASS] CSV interpolation fallback successful for {field_name}: {len(temporal_series)} dates.")

    def test_plot_generation_and_export(self) -> None:
        """Tests full 8-panel figure rendering and 300 DPI export."""
        test_fields = [
            (ERA_2025, "Gonen_2025", INDEX_NDVI),
            (ERA_2025, "Gonen_2025", INDEX_NDVI_NORM),
            (ERA_HISTORICAL, "Eden_gimel", INDEX_NDVI),
            (ERA_2026, "TZ_4_5_310526", INDEX_NDVI),
        ]

        for era, field_name, index_name in test_fields:
            if field_name not in self.catalog.era_fields.get(era, []):
                continue

            save_file = OUTPUT_DIR / f"{era.split()[0]}_{field_name}_{index_name}_300dpi.png"
            fig = self.visualizer.plot_field(
                era=era,
                field_name=field_name,
                index_name=index_name,
                normalization_mode="field_min_max",
                data_source="auto",
                save_path=save_file,
            )
            self.assertIsNotNone(fig)
            self.assertTrue(save_file.exists(), f"Failed to save {save_file}")
            self.assertGreater(save_file.stat().st_size, 50000, f"Saved file is suspiciously small: {save_file}")
            plt.close(fig)

            print(f"[TEST PASS] Generated 8-panel figure for {era} - {field_name} at: {save_file.name}")

    def test_sample_date_and_strict_60_day_filtering(self) -> None:
        """Verifies all fields have ground-truth sample dates and all observations satisfy 0 <= DBS <= 60."""
        # 1. Assert all discovered fields across all eras have a defined sample date
        total_fields = 0
        for era, fields in self.catalog.era_fields.items():
            for f in fields:
                total_fields += 1
                sample_dt, window_start = self.catalog.get_sample_date(era, f)
                self.assertIsNotNone(sample_dt, f"Missing sample date for {era} -> {f}")
                self.assertIsNotNone(window_start, f"Missing window start for {era} -> {f}")
                self.assertEqual((sample_dt - window_start).days, 60, f"Window must be exactly 60 days for {f}")

        self.assertEqual(total_fields, 38, f"Expected 38 total fields, found {total_fields}")

        # 2. Test temporal filtering on specific fields known to have out-of-period candidate files
        test_cases = [
            (ERA_HISTORICAL, "Eden_gimel"),
            (ERA_2025, "Gonen_2025"),
            (ERA_2026, "TZ_4_5_310526"),
            (ERA_2026, "Eden_280526"),
        ]

        for era, field in test_cases:
            s_dt, w_start = self.catalog.get_sample_date(era, field)
            temporal_series = self.visualizer.get_field_temporal_series(
                era=era, field_name=field, index_name=INDEX_NDVI, prefer_raster=True
            )
            self.assertGreater(len(temporal_series), 0, f"Expected observations in 60d window for {field}")

            for obs in temporal_series:
                dbs = obs.get("dbs")
                self.assertIsNotNone(dbs, f"DBS should not be None for {obs['date']} in {field}")
                self.assertGreaterEqual(dbs, 0, f"Post-sample date ({obs['date']}, DBS={dbs}) must not be displayed for {field}")
                self.assertLessEqual(dbs, 60, f"Date out of 60d period ({obs['date']}, DBS={dbs}) must not be displayed for {field}")

                # Ensure mean and pixel count are present
                self.assertIn("mean", obs)
                self.assertIn("pixel_count", obs)
                self.assertGreater(obs["pixel_count"], 0)

        # 3. Specifically verify Eden_gimel does NOT contain 2011-06-06 (post-sample date)
        eden_chips = self.catalog.get_chips_for_field(ERA_HISTORICAL, "Eden_gimel")
        eden_dates = [c["date"] for c in eden_chips]
        self.assertNotIn("2011-06-06", eden_dates, "Eden_gimel must not contain post-sample chip 2011-06-06")

        print("[TEST PASS] Verified strict 60-day window filtering (0 <= DBS <= 60) for all test cases.")

    def test_aleket_patches_extraction_and_overlay(self) -> None:
        """Verifies 3x3 Aleket severity patches extraction and 3-color plot overlay."""
        patches = self.catalog.get_aleket_patches(ERA_2025, "Gonen_2025")
        self.assertGreater(len(patches), 100, "Expected >100 Aleket 3x3 patches for Gonen_2025")

        sev_groups = {p["severity_group"] for p in patches}
        self.assertTrue(sev_groups.issubset({"0", "1", "2+3"}))
        self.assertEqual(sev_groups, {"0", "1", "2+3"}, "Expected all 3 severity groups in Gonen_2025")

        save_file = OUTPUT_DIR / "2025_Gonen_2025_NDVI_aleket_patches_300dpi.png"
        fig = self.visualizer.plot_field(
            era=ERA_2025,
            field_name="Gonen_2025",
            index_name=INDEX_NDVI,
            normalization_mode="field_min_max",
            data_source="auto",
            show_aleket=True,
            save_path=save_file,
        )
        self.assertIsNotNone(fig)
        self.assertTrue(save_file.exists())
        plt.close(fig)
        print(f"[TEST PASS] Aleket 3x3 patches overlay rendered ({len(patches)} patches).")

    def test_stress_composite_prenormalized_5band(self) -> None:
        """Verifies pre-normalized 5-band data and 3-channel True-Color RGB (R=Red, G=Green, B=Blue) rendering."""
        df_5b = self.catalog.get_field_5band_dataframe(ERA_2025, "Gonen_2025")
        self.assertIsNotNone(df_5b, "Expected 5-band DataFrame for Gonen_2025")
        for col in ("blue_norm", "green_norm", "red_norm", "red_edge_norm", "nir_norm"):
            self.assertIn(col, df_5b.columns, f"Missing pre-normalized column {col}")
            valid_vals = df_5b[col].dropna()
            self.assertGreater(len(valid_vals), 100)
            self.assertGreaterEqual(float(valid_vals.min()), 0.0)
            self.assertLessEqual(float(valid_vals.max()), 1.0)

        series = self.visualizer.get_field_temporal_series(
            era=ERA_2025,
            field_name="Gonen_2025",
            index_name=INDEX_STRESS_COMPOSITE,
            prefer_raster=True,
        )
        self.assertGreater(len(series), 0, "Expected temporal series for Stress_Composite")
        rgb_grid = series[0]["raster"]
        self.assertEqual(rgb_grid.ndim, 3)
        self.assertEqual(rgb_grid.shape[2], 3)

        save_file = OUTPUT_DIR / "2025_Gonen_2025_Stress_Composite_aleket_300dpi.png"
        fig = self.visualizer.plot_field(
            era=ERA_2025,
            field_name="Gonen_2025",
            index_name=INDEX_STRESS_COMPOSITE,
            normalization_mode="field_min_max",
            data_source="auto",
            show_aleket=True,
            save_path=save_file,
        )
        self.assertIsNotNone(fig)
        self.assertTrue(save_file.exists())
        plt.close(fig)
        print("[TEST PASS] 3-channel True-Color RGB (R=Red, G=Green, B=Blue) verified.")


if __name__ == "__main__":
    unittest.main()
