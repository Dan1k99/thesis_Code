import os
import glob
import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import pyproj
from datetime import datetime
from shapely.geometry import Point
import fiona
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# --- Configuration ---
HIST_DIR = "datasets/historical/pixel_level"
DIR_2025 = "datasets/2025/pixel_level"
HIST_OUT_DIR = "buffer_STD_pixel_historical"
OUT_2025_DIR = "buffer_STD_pixel_2025"
POLYGON_GPKG_PATH = "qgis/all_layers_with_polygons.gpkg"
TARGET_CRS = "EPSG:32636"

os.makedirs(HIST_OUT_DIR, exist_ok=True)
os.makedirs(OUT_2025_DIR, exist_ok=True)

# Set academic visualization font sizes
plt.rc('font', size=11)
plt.rc('axes', titlesize=13, labelsize=12)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)
plt.rc('legend', fontsize=9.5)

MAPPING_2025_REVERSE = {
    "Gonen_2025": "Gonen_2025",
    "gonen_maagar_220725": "gonen_maagar_220725_poly",
    "Havat_mataim_7.7.2025": "Havat_mataim_7.7.2025_poly",
    "hazorea_100825": "hazorea_100825_poly",
    "Kfar_sald_shaked_east_240725": "Kfar_sald_shaked_east_240725_poly",
    "manara_160725": "manara_160725_poly",
    "rimonim_100725": "rimonim_100725_poly",
    "Sasa_7_3.8.25": "Sasa_7_3.8.25_poly",
    "Shamir_har_100725": "Shamir_har_100725_poly",
    "Havat_gadash_25": "Havat_gadash_25"
}

def get_polygon_geometry(short_name, year_group, poly_layers):
    """Retrieves the field polygon geometry and projects it to EPSG:32636."""
    if year_group == "2025":
        poly_layer_name = MAPPING_2025_REVERSE.get(short_name, short_name)
    else:
        poly_layer_name = short_name

    if poly_layer_name not in poly_layers:
        print(f"    [WARNING] Polygon layer {poly_layer_name} not found in GPKG.")
        return None

    try:
        gdf_poly = gpd.read_file(POLYGON_GPKG_PATH, layer=poly_layer_name)
        if gdf_poly.empty:
            return None
        gdf_poly_proj = gdf_poly.to_crs(TARGET_CRS)
        return gdf_poly_proj.geometry.iloc[0]
    except Exception as e:
        print(f"    [ERROR] Failed to load polygon layer {poly_layer_name}: {e}")
        return None

def plot_pixel_buffer_std_field(csv_path, year_group, poly_layers):
    """Processes a single field's pixel-level CSV and generates the buffer STD plot."""
    short_name = os.path.basename(csv_path).replace("_pixel_features.csv", "")
    out_dir = HIST_OUT_DIR if year_group == "historical" else OUT_2025_DIR
    
    print(f"Processing field: {short_name} ({year_group})...")
    
    # Read the CSV
    df = pd.read_csv(csv_path)
    
    # Drop rows without valid lat, long, and ndvi
    df = df.dropna(subset=['lat', 'long', 'ndvi', 'Days_Before_Sample'])
    if df.empty:
        print(f"  [SKIP] {short_name}: No valid NDVI data.")
        return

    # Filter to closest date before sampling
    df_before = df[df['Days_Before_Sample'] > 0]
    if df_before.empty:
        df_before = df
        
    if df_before.empty:
        print(f"  [SKIP] {short_name}: No valid temporal records.")
        return

    min_days = df_before['Days_Before_Sample'].min()
    df_closest = df_before[df_before['Days_Before_Sample'] == min_days].copy()

    # Load polygon geometry
    poly_geom = get_polygon_geometry(short_name, year_group, poly_layers)
    if poly_geom is None:
        return

    # Create GeoDataFrame of pixel centroids and project to target CRS
    gdf = gpd.GeoDataFrame(
        df_closest, geometry=gpd.points_from_xy(df_closest['long'], df_closest['lat']), crs="EPSG:4326"
    ).to_crs(TARGET_CRS)

    # CRS Alignment Assertion
    assert gdf.crs.to_epsg() == 32636, f"Expected EPSG:32636, got {gdf.crs}"

    # Compute signed distance to boundary
    field_boundary = poly_geom.boundary
    distances = []
    for idx, row in gdf.iterrows():
        pt = row.geometry
        dist = pt.distance(field_boundary)
        if not poly_geom.contains(pt):
            dist = -dist
        distances.append(dist)
    gdf['dist_to_border'] = distances

    # Bin distances (10m intervals, centered at -10, 0, 10, 20...)
    # Bins of size 10 starting at -15: [-15, -5], [-5, 5], [5, 15]...
    bins = np.arange(-15, 105, 10)
    gdf['dist_bin'] = pd.cut(gdf['dist_to_border'], bins=bins)
    gdf['bin_center'] = gdf['dist_bin'].apply(lambda x: x.mid if not pd.isna(x) else np.nan)

    # Group by bin_center and compute STD of NDVI
    grouped = gdf.groupby('bin_center', observed=False)['ndvi'].agg(['std', 'count']).reset_index()
    # Filter groups with fewer than 2 pixels (cannot compute STD)
    grouped = grouped[grouped['count'] >= 2]

    if grouped.empty:
        print(f"  [SKIP] {short_name}: Insufficient pixels in bins to compute standard deviation.")
        return

    # Sort by bin_center to ensure connected lines
    grouped = grouped.sort_values('bin_center')

    # Visualizing standard deviation vs. distance from border
    plt.figure(figsize=(9.5, 5.5))
    plt.plot(
        grouped['bin_center'], 
        grouped['std'], 
        marker='o', 
        markersize=6, 
        linewidth=2.5, 
        color='#2e7d32', 
        label="Pixel-level NDVI STD"
    )

    # Title & axis labels
    plt.title(f"NDVI Standard Deviation vs. Distance from Border (Pixel Grid)\nField: {short_name}", 
              fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Distance from Field Border (Meters)", fontsize=12)
    plt.ylabel("NDVI Standard Deviation (STD)", fontsize=12)
    plt.xlim(-15, 100)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='upper right', frameon=True, shadow=True)

    # Annotation box for layout hygiene and stats metadata
    total_n = len(gdf)
    annotation_text = f"Total Pixels (n) = {total_n}\nClosest image: {min_days} days before sampling"
    plt.text(0.02, 0.98, annotation_text, transform=plt.gca().transAxes, fontsize=9.5, va='top',
             bbox=dict(facecolor='white', alpha=0.85, edgecolor='gray', boxstyle='round,pad=0.5'))

    plt.tight_layout()

    # Save output plot
    file_suffix = short_name.lower().replace(" ", "_")
    out_path = os.path.join(out_dir, f"{file_suffix}_pixel_buffer_std.png")
    plt.savefig(out_path, dpi=300, facecolor='white', bbox_inches='tight')
    plt.close()
    print(f"  [SUCCESS] Saved plot to {out_path}")

def main():
    if not os.path.exists(POLYGON_GPKG_PATH):
        print(f"[ERROR] GPKG path {POLYGON_GPKG_PATH} does not exist.")
        return

    # List layers to check geometry availability
    print("Loading polygon layers list from GPKG...")
    poly_layers = fiona.listlayers(POLYGON_GPKG_PATH)
    print(f"Loaded {len(poly_layers)} layer definitions.")

    # 1. Process Historical fields
    print("\n--- Processing Historical fields ---")
    hist_files = glob.glob(os.path.join(HIST_DIR, "*_pixel_features.csv"))
    print(f"Found {len(hist_files)} historical pixel CSV files.")
    for f in hist_files:
        plot_pixel_buffer_std_field(f, "historical", poly_layers)

    # 2. Process 2025 fields
    print("\n--- Processing 2025 fields ---")
    files_2025 = glob.glob(os.path.join(DIR_2025, "*_pixel_features.csv"))
    print(f"Found {len(files_2025)} 2025 pixel CSV files.")
    for f in files_2025:
        plot_pixel_buffer_std_field(f, "2025", poly_layers)

    print("\nAll pixel standard deviation plots completed successfully.")

if __name__ == "__main__":
    main()