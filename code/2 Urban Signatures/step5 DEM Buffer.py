import os
import geopandas as gpd
import pandas as pd
import rasterio
from rasterstats import zonal_stats
import numpy as np
import warnings
import time

# --- NEW: 1. 創建一個輔助函數以避免代碼重複 ---
def _get_valid_aspect_pixels(zone_pixels):
    """
    (輔助函數) 從 zonal_stats 獲取有效的坡向像元。
    zone_pixels 是一個 NumPy masked array。
    此函數會排除 NoData (mask) 和 -1 (平地)。
    """
    valid_pixels = zone_pixels[~zone_pixels.mask & (zone_pixels != -1)]
    return valid_pixels

# --- NEW: 2. 為四個象限創建獨立的計算函數 ---

def calculate_ne_prop(zone_pixels):
    """計算東北坡向 (0-90度) 的像元比例"""
    valid_pixels = _get_valid_aspect_pixels(zone_pixels)
    if valid_pixels.size == 0:
        return 0.0
    # 東北 (0-90)
    count = np.sum((valid_pixels >= 0) & (valid_pixels <= 90))
    return count / valid_pixels.size

def calculate_se_prop(zone_pixels):
    """計算東南坡向 (90-180度) 的像元比例"""
    valid_pixels = _get_valid_aspect_pixels(zone_pixels)
    if valid_pixels.size == 0:
        return 0.0
    # 東南 (>90 - 180) - 使用 >90 來避免與 NE 重疊
    count = np.sum((valid_pixels > 90) & (valid_pixels <= 180))
    return count / valid_pixels.size

def calculate_sw_prop(zone_pixels):
    """計算西南坡向 (180-270度) 的像元比例"""
    valid_pixels = _get_valid_aspect_pixels(zone_pixels)
    if valid_pixels.size == 0:
        return 0.0
    # 西南 (>180 - 270)
    count = np.sum((valid_pixels > 180) & (valid_pixels <= 270))
    return count / valid_pixels.size

def calculate_nw_prop(zone_pixels):
    """計算西北坡向 (270-360度) 的像元比例"""
    valid_pixels = _get_valid_aspect_pixels(zone_pixels)
    if valid_pixels.size == 0:
        return 0.0
    # 西北 (>270 - 360)
    count = np.sum((valid_pixels > 270) & (valid_pixels <= 360))
    return count / valid_pixels.size

# (原始的 calculate_se_aspect_proportion 函數現在已被上述四個函數取代)


def extract_terrain_statistics():
    """
    Uses Zonal Statistics to batch extract terrain metrics.
    (已更新為計算 NE, SE, SW, NW 坡向比例)
    """
    start_time = time.time()
    print("Script started: Extracting terrain statistics...")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # --- 1. Configure paths and variables ---
    STATION_ID_FIELD = "Station_Co"
    buffer_base_path = r"D:\A-Projects\Extreme Precipitation HK Project\HK region shp"
    raster_base_path = r"D:\A-Projects\Extreme Precipitation HK Project\Terrain_HK"
    output_csv_path = r"D:\A-Projects\Extreme Precipitation HK Project\Terrain_HK\Terrain_Statistics.csv" # 使用 v3 作為新輸出

    buffer_configs = [
        ("stations_1km.shp", 1),
        ("stations_3km.shp", 3),
        ("stations_5km.shp", 5)
    ]

    # --- NEW: 3. 更新 raster_configs ---
    raster_configs = [
        ("HKSAR_DTM_WGS1984.tif", ['mean', 'std'], None, "Elev"),
        ("Slope_HKSAR_WGS1984.tif", ['mean'], None, "Slope"),
        (
            "Aspect_HKSAR_WGS1984.tif", 
            None, # stats_list
            {   # add_stats (stats_dict)
                'ne_prop': calculate_ne_prop,
                'se_prop': calculate_se_prop,
                'sw_prop': calculate_sw_prop,
                'nw_prop': calculate_nw_prop
            }, 
            "AspectProp" # col_prefix (使用一個更通用的前綴)
        )
    ]

    all_stations_results = []
    first_raster_path = os.path.join(raster_base_path, raster_configs[0][0])

    # --- 2. Get raster CRS ---
    try:
        with rasterio.open(first_raster_path) as src:
            target_crs = src.crs
            print(f"Target raster CRS detected: {target_crs}")
    except Exception as e:
        print(f"Error opening raster {first_raster_path} to get CRS: {e}")
        return

    # --- 3. Loop through buffer files ---
    for buffer_shp_name, buffer_km in buffer_configs:
        buffer_shp_path = os.path.join(buffer_base_path, buffer_shp_name)

        if not os.path.exists(buffer_shp_path):
            print(f"Warning: Buffer file not found: {buffer_shp_path}. Skipping.")
            continue

        print(f"\n--- Processing {buffer_km}km buffers ({buffer_shp_name}) ---")
        try:
            gdf_buffers = gpd.read_file(buffer_shp_path)
        except Exception as e:
            print(f"   Error reading buffer shapefile {buffer_shp_name}: {e}")
            continue 

        if gdf_buffers.crs != target_crs:
            print(f"   Reprojecting buffers from {gdf_buffers.crs} to {target_crs}...")
            try:
                gdf_buffers = gdf_buffers.to_crs(target_crs)
                print("   Reprojection complete.")
            except Exception as e:
                print(f"   Error reprojecting buffer shapefile: {e}. Skipping this buffer size.")
                continue

        if STATION_ID_FIELD not in gdf_buffers.columns:
            print(f"   Error: Station ID field '{STATION_ID_FIELD}' not found in {buffer_shp_name}. Columns available: {gdf_buffers.columns.tolist()}")
            continue 

        gdf_results_for_buffer = gdf_buffers[[STATION_ID_FIELD]].copy()

        # --- 4. Loop through rasters and calculate Zonal Stats ---
        for raster_name, stats_list, stats_dict, col_prefix in raster_configs:
            raster_path = os.path.join(raster_base_path, raster_name)
            if not os.path.exists(raster_path):
                print(f"   Warning: Raster file not found: {raster_path}. Skipping this raster.")
                continue

            print(f"   Calculating stats for: {raster_name}...")

            nodata_val = None
            try:
                with rasterio.open(raster_path) as src:
                    nodata_val = src.nodata 
                    if nodata_val is not None:
                        print(f"       Using NoData value from raster: {nodata_val}")
                    else:
                        print("       Raster does not have a NoData value specified in metadata.")
            except Exception as e:
                print(f"       Warning: Could not read NoData value from {raster_name}: {e}")

            try:
                zstats = zonal_stats(
                    gdf_buffers,
                    raster_path,
                    stats=stats_list if stats_list else [],
                    add_stats=stats_dict if stats_dict else None,
                    geojson_out=True,
                    all_touched=True,
                    nodata=nodata_val
                )

                properties_list = [item['properties'] for item in zstats if item and 'properties' in item]
                if not properties_list:
                       print(f"       Warning: zonal_stats returned no results for {raster_name}.")
                       continue 

                df_zstats = pd.DataFrame(properties_list)

                if STATION_ID_FIELD not in df_zstats.columns:
                    print(f"       Error: Station ID field '{STATION_ID_FIELD}' missing in zonal_stats results for {raster_name}.")
                    print(f"       Columns returned by zonal_stats: {df_zstats.columns.tolist()}")
                    continue 

                rename_dict = {}
                calculated_stats_names = []
                if stats_list:
                    calculated_stats_names.extend(stats_list)
                if stats_dict:
                    # 鍵 (keys) 就是我們在 `add_stats` 中定義的名稱, e.g., 'ne_prop', 'se_prop'
                    calculated_stats_names.extend(stats_dict.keys())

                for stat_name in calculated_stats_names:
                    if stat_name in df_zstats.columns:
                        new_col_name = f"{col_prefix}_{stat_name}_{buffer_km}km"
                        rename_dict[stat_name] = new_col_name
                    else:
                        print(f"       Warning: Stat '{stat_name}' not found in zonal_stats results for {raster_name}.")

                df_zstats.rename(columns=rename_dict, inplace=True)

                cols_to_merge = [col for col in df_zstats.columns if col.startswith(col_prefix)]
                gdf_results_for_buffer = pd.merge(
                    gdf_results_for_buffer,
                    df_zstats[[STATION_ID_FIELD] + cols_to_merge],
                    on=STATION_ID_FIELD,
                    how='left'
                )

            except ValueError as ve:
                 print(f"       ValueError during zonal stats for {raster_name}: {ve}")
            except Exception as e:
                print(f"       Unexpected Error during zonal stats for {raster_name}: {e}")


        print(f"   Finished processing stats for {buffer_km}km buffer.")
        all_stations_results.append(gdf_results_for_buffer)

    # --- 5. Merge all buffer results and save ---
    if not all_stations_results:
        print("\nError: No results were generated across all buffers.")
        return

    print("\n--- Merging results from all buffer distances ---")
    final_df = all_stations_results[0]
    for i in range(1, len(all_stations_results)):
        df_to_merge = all_stations_results[i]
        cols_to_merge = [col for col in df_to_merge.columns if col != STATION_ID_FIELD]
        final_df = pd.merge(final_df, df_to_merge[[STATION_ID_FIELD] + cols_to_merge], on=STATION_ID_FIELD, how='outer')

    try:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        final_df.to_csv(output_csv_path, index=False)
        end_time = time.time()
        print("\n================================")
        print(f"Success! Terrain statistics saved to: {output_csv_path}")
        print(f"Total rows: {len(final_df)}")
        print(f"Total execution time: {(end_time - start_time):.2f} seconds")
        print("================================")
    except Exception as e:
        print(f"Error saving final CSV file: {e}")

# --- Execute function ---
if __name__ == "__main__":
    extract_terrain_statistics()