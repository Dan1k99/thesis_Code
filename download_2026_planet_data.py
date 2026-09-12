import os
import sys
import json
import time
import requests
import geopandas as gpd
from datetime import datetime, timedelta
from shapely.ops import unary_union
from shapely.geometry import mapping
from dotenv import load_dotenv

load_dotenv()
load_dotenv(os.path.expanduser('~/.env'))
load_dotenv(r"c:\Users\dani9\.gemini\antigravity\scratch\thesis_Code\.env")

PLANET_API_KEY = os.getenv("PLANET_API_KEY")

SEARCH_URL = "https://api.planet.com/data/v1/quick-search"
ORDERS_URL = "https://api.planet.com/compute/ops/orders/v2"

FIELD_CONFIG = {
    "TZ_4_5": {
        "polygon_id": 11,
        "sample_date": "2026-05-31",
        "point_layer": "TZ_4_5_310526"
    },
    "TZ_airport_S_280526": {
        "polygon_id": 13,
        "sample_date": "2026-05-28",
        "point_layer": "TZ_airport_S_280526"
    },
    "Eden_which": {
        "polygon_id": 1,
        "sample_date": "2026-05-28",
        "point_layer": "Eden_280526"
    },
    "TZ_airport_N_270526": {
        "polygon_id": 12,
        "sample_date": "2026-05-27",
        "point_layer": "TZ_airport_N_270526"
    }
}

def verify_credentials():
    if not PLANET_API_KEY:
        print("[ERROR] PLANET_API_KEY is not set.")
        sys.exit(1)
    
    res = requests.get("https://api.planet.com/data/v1/item-types", auth=(PLANET_API_KEY, ""))
    if res.status_code != 200:
        print(f"[ERROR] Planet API authentication failed (HTTP {res.status_code}): {res.text}")
        sys.exit(1)
    print("[SUCCESS] Planet API Key authenticated successfully.")

def search_scenes_for_field(poly_geom, source_crs, sample_date_str):
    sample_dt = datetime.strptime(sample_date_str, "%Y-%m-%d")
    geom_json = gpd.GeoSeries([poly_geom], crs=source_crs).to_crs("EPSG:4326").iloc[0].__geo_interface__
    
    start_iso = "2026-01-01T00:00:00.000Z"
    end_iso = (sample_dt + timedelta(days=1)).strftime("%Y-%m-%dT23:59:59.000Z")
    
    query = {
        "item_types": ["PSScene"],
        "filter": {
            "type": "AndFilter",
            "config": [
                {
                    "type": "GeometryFilter",
                    "field_name": "geometry",
                    "config": geom_json
                },
                {
                    "type": "DateRangeFilter",
                    "field_name": "acquired",
                    "config": {
                        "gte": start_iso,
                        "lte": end_iso
                    }
                },
                {
                    "type": "RangeFilter",
                    "field_name": "cloud_cover",
                    "config": {
                        "lt": 0.50
                    }
                }
            ]
        }
    }
    
    res = requests.post(f"{SEARCH_URL}?_page_size=250", json=query, auth=(PLANET_API_KEY, ""))
    if res.status_code != 200:
        print(f"  [ERROR] Search failed (HTTP {res.status_code}): {res.text}")
        return []
    
    features = res.json().get("features", [])
    item_ids = [f["id"] for f in features]
    return item_ids

def download_planet_order(order_id, output_dir):
    order_url = f"{ORDERS_URL}/{order_id}"
    print(f"  Monitoring order {order_id}...")
    while True:
        res = requests.get(order_url, auth=(PLANET_API_KEY, ""))
        if res.status_code != 200:
            time.sleep(10)
            continue
            
        data = res.json()
        state = data.get("state")
        
        if state == "success":
            print(f"  [SUCCESS] Order {order_id} is ready! Downloading files...")
            results = data.get("_links", {}).get("results", [])
            for item in results:
                name = item.get("name", "")
                location = item.get("location", "")
                if location and (name.endswith(".tif") or name.endswith(".json")):
                    filename = os.path.basename(name)
                    dest = os.path.join(output_dir, filename)
                    if os.path.exists(dest):
                        continue
                    print(f"    Downloading {filename}...")
                    r = requests.get(location, stream=True)
                    with open(dest, 'wb') as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            f.write(chunk)
            print(f"  [SUCCESS] Batch download for order {order_id} completed!")
            break
        elif state in ["failed", "partial"]:
            last_msg = data.get("last_message", "")
            print(f"  [ERROR] Order {order_id} failed with state: {state} - Message: {last_msg}")
            break
            
        time.sleep(15)

def main():
    verify_credentials()
    
    poly_path = os.path.join(".", "drive-download-20260829T081833Z-1-001", "Tomato_polygon_2026.shp")
    poly_gdf = gpd.read_file(poly_path)
    print(f"Loaded {len(poly_gdf)} field polygons.", flush=True)
    
    target_polys = []
    all_item_ids = set()
    
    for poly_name, config in FIELD_CONFIG.items():
        sub = poly_gdf[poly_gdf["id"] == config["polygon_id"]]
        if sub.empty:
            sub = poly_gdf[poly_gdf["name"] == poly_name]
        if sub.empty:
            continue
            
        target_polys.append(sub.iloc[0].geometry)
        item_ids = search_scenes_for_field(sub.iloc[0].geometry, poly_gdf.crs, config["sample_date"])
        all_item_ids.update(item_ids)
        print(f"Field [{poly_name}] -> Found {len(item_ids)} scenes.", flush=True)
        
    all_item_list = list(all_item_ids)
    print(f"\nTotal Unique Scenes: {len(all_item_list)}", flush=True)
    
    output_dir = os.path.join(".", "data", "raw_chips_2026")
    os.makedirs(output_dir, exist_ok=True)
    
    sub_wgs84 = gpd.GeoSeries(target_polys, crs=poly_gdf.crs).to_crs("EPSG:4326")
    aoi_geojson = mapping(unary_union(sub_wgs84))
    
    # Split into batches of 25 items per order
    batch_size = 25
    batches = [all_item_list[i:i + batch_size] for i in range(0, len(all_item_list), batch_size)]
    print(f"Submitting {len(batches)} batches of up to {batch_size} scenes each...", flush=True)
    
    for idx, batch_ids in enumerate(batches, 1):
        print(f"\n=== Placing Order for Batch {idx}/{len(batches)} ({len(batch_ids)} scenes) ===", flush=True)
        order_payload = {
            "name": f"2026_Tomato_Fields_8Band_Batch_{idx}",
            "products": [
                {
                    "item_ids": batch_ids,
                    "item_type": "PSScene",
                    "product_bundle": "analytic_8b_sr_udm2"
                }
            ],
            "tools": [
                {
                    "clip": {
                        "aoi": aoi_geojson
                    }
                }
            ]
        }
        
        order_res = requests.post(ORDERS_URL, json=order_payload, auth=(PLANET_API_KEY, ""))
        if order_res.status_code in [200, 201, 202]:
            order_id = order_res.json()["id"]
            print(f"  [SUCCESS] Batch {idx} Order Created! Order ID: {order_id}", flush=True)
            download_planet_order(order_id, output_dir)
        else:
            print(f"  [ERROR] Batch {idx} Order failed (HTTP {order_res.status_code}): {order_res.text}", flush=True)

if __name__ == "__main__":
    main()
