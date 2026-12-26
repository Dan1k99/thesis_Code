"""
Unit test to verify the Web Server endpoints in app.py.
"""

import threading
import time
import urllib.request
import json
import unittest
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import launch_web_server, find_available_port


class TestWebServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = find_available_port(8090)
        cls.server = launch_web_server(port=cls.port, open_browser=False)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_root_html(self):
        url = f"http://127.0.0.1:{self.port}/"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            html = response.read().decode("utf-8")
            self.assertIn("Multi-Temporal Field Index Visualizer", html)
            self.assertIn("era-select", html)
            self.assertIn("metric-sample-date", html)
            self.assertIn("observation-tbody", html)
            self.assertIn("btn-aleket", html)
            self.assertIn('data-index="Stress_Composite"', html)
            self.assertNotIn('data-index="NDRE"', html)

    def test_api_catalog(self):
        url = f"http://127.0.0.1:{self.port}/api/catalog"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertIn("eras", data)
            self.assertIn("fields_by_era", data)
            self.assertIn("indices", data)
            self.assertIn("NDVI_norm", data["indices"])
            self.assertIn("Stress_Composite", data["indices"])
            self.assertNotIn("NDRE", data["indices"])
            self.assertGreater(len(data["eras"]), 0)

    def test_api_field_data(self):
        url = f"http://127.0.0.1:{self.port}/api/field_data?era=2025&field=Gonen_2025&index=NDVI"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertEqual(data["field"], "Gonen_2025")
            self.assertEqual(data["sample_date"], "2025-06-30")
            self.assertEqual(data["window_start"], "2025-05-01")
            self.assertEqual(data["window_days"], 60)
            self.assertIn("observations", data)
            self.assertGreater(len(data["observations"]), 0)
            self.assertIn("aleket_summary", data)
            self.assertGreater(data["aleket_summary"]["total"], 0)

            # Assert all observations have 0 <= dbs <= 60
            for obs in data["observations"]:
                self.assertGreaterEqual(obs["dbs"], 0)
                self.assertLessEqual(obs["dbs"], 60)
                self.assertIsNotNone(obs["mean"])
                self.assertGreater(obs["pixel_count"], 0)

    def test_api_render_with_aleket_patches(self):
        url = f"http://127.0.0.1:{self.port}/api/render?era=2025&field=Gonen_2025&index=NDVI&norm=field_min_max&aleket=1&dpi=100"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/png")
            img_bytes = response.read()
            self.assertGreater(len(img_bytes), 10000)
            self.assertEqual(img_bytes[:8], b"\x89PNG\r\n\x1a\n")

    def test_api_field_data_ndvi_norm(self):
        url = f"http://127.0.0.1:{self.port}/api/field_data?era=2025&field=Gonen_2025&index=NDVI_norm"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            data = json.loads(response.read().decode("utf-8"))
            self.assertEqual(data["field"], "Gonen_2025")
            self.assertEqual(data["index"], "NDVI_norm")
            self.assertIn("observations", data)
            self.assertGreater(len(data["observations"]), 0)
            for obs in data["observations"]:
                self.assertIsNotNone(obs["mean"])
                self.assertGreater(obs["pixel_count"], 0)

    def test_api_render(self):
        url = f"http://127.0.0.1:{self.port}/api/render?era=2025&field=Gonen_2025&index=NDVI&norm=field_min_max&dpi=100"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/png")
            img_bytes = response.read()
            self.assertGreater(len(img_bytes), 10000)
            self.assertEqual(img_bytes[:8], b"\x89PNG\r\n\x1a\n")

    def test_api_render_ndvi_norm(self):
        url = f"http://127.0.0.1:{self.port}/api/render?era=2025&field=Gonen_2025&index=NDVI_norm&norm=field_min_max&dpi=100"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/png")
            img_bytes = response.read()
            self.assertGreater(len(img_bytes), 10000)
            self.assertEqual(img_bytes[:8], b"\x89PNG\r\n\x1a\n")

    def test_api_render_stress_composite(self):
        url = f"http://127.0.0.1:{self.port}/api/render?era=2025&field=Gonen_2025&index=Stress_Composite&norm=field_min_max&aleket=1&dpi=100"
        with urllib.request.urlopen(url) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/png")
            img_bytes = response.read()
            self.assertGreater(len(img_bytes), 10000)
            self.assertEqual(img_bytes[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
