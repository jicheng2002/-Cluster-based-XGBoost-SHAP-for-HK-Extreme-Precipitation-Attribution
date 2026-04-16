import os
import geopandas as gpd
import rasterio
from rasterio.mask import mask
import warnings

def clip_rasters_with_geopandas(station_id_field, buffer_base_path, raster_base_path, output_base_path, years, buffer_configs):
    """
    Batch clip rasters using Geopandas and Rasterio.
    """
    print("Script started... Using Rasterio and Geopandas.")

    # Suppress RuntimeWarning that may occur during clipping
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # Loop 1: Iterate through buffer configurations (1km, 3km, 5km)
    for buffer_km, buffer_shp_name, output_folder_name in buffer_configs:
        
        buffer_shp_path = os.path.join(buffer_base_path, buffer_shp_name)
        output_folder_path = os.path.join(output_base_path, output_folder_name)
        
        # Ensure the output folder exists
        os.makedirs(output_folder_path, exist_ok=True)
        
        print(f"\n--- Processing {buffer_km}km buffers ---")
        
        # Load the buffer shapefile
        if not os.path.exists(buffer_shp_path):
            print(f"  Error: Buffer file not found {buffer_shp_path}. Skipping this buffer.")
            continue
            
        print(f"  Loading buffers: {buffer_shp_name}...")
        gdf_buffers = gpd.read_file(buffer_shp_path)
        print(f"  Buffers loaded, containing {len(gdf_buffers)} stations.")
        
        raster_crs = None # To store the raster's coordinate system
        
        # Loop 2: Iterate through years (1985 ... 2022)
        for year in years:
            
            raster_name = f"CLCD_v01_{year}_albert.tif"
            raster_path = os.path.join(raster_base_path, raster_name)
            
            if not os.path.exists(raster_path):
                print(f"  Warning: {raster_name} not found. Skipping this year.")
                continue
                
            print(f"  Processing year: {year}")
            
            # Open the raster file using a 'with' statement
            with rasterio.open(raster_path) as src:
                
                # On first run, check and unify coordinate systems
                if raster_crs is None:
                    raster_crs = src.crs
                    if gdf_buffers.crs != raster_crs:
                        print(f"  CRS mismatch detected. Reprojecting buffer CRS to match raster...")
                        gdf_buffers = gdf_buffers.to_crs(raster_crs)
                        print(f"  Buffer CRS updated to: {raster_crs}")
                
                meta = src.meta.copy()

                # Loop 3: Iterate through each station in the shapefile (49 stations)
                for index, station_buffer in gdf_buffers.iterrows():
                    
                    station_id = station_buffer[station_id_field]
                    
                    # Clean the station ID to prevent invalid characters in filename
                    clean_station_id = str(station_id).replace(" ", "_").replace("/", "-")
                    
                    # Construct the output filename
                    output_name = f"{clean_station_id}_{buffer_km}km_{year}.tif"
                    output_path = os.path.join(output_folder_path, output_name)
                    
                    # Check if it already exists
                    if os.path.exists(output_path):
                        # print(f"    - Exists: {output_name}. Skipping.")
                        continue

                    try:
                        # Extract the geometry for the current station
                        geometry = [station_buffer.geometry]
                        
                        # Perform the clip (mask)
                        out_image, out_transform = mask(src, geometry, crop=True)
                        
                        # Update the output metadata
                        out_meta = meta.copy()
                        out_meta.update({
                            "driver": "GTiff",
                            "height": out_image.shape[1],
                            "width": out_image.shape[2],
                            "transform": out_transform,
                            "compress": "lzw" # Optional: add compression
                        })
                        
                        # Save the clipped file
                        with rasterio.open(output_path, "w", **out_meta) as dest:
                            dest.write(out_image)
                            
                    except ValueError as e:
                        # If the buffer is completely outside the raster bounds, mask will raise an error
                        print(f"    - Warning: Clip failed for station {clean_station_id} (year {year}). Buffer might be outside raster extent. {e}")
                    except Exception as e:
                        print(f"    - Error: Unknown error clipping station {clean_station_id} (year {year}): {e}")

            print(f"  Finished year: {year}")
            
        print(f"--- {buffer_km}km buffers processing complete ---")

    print("\n================================")
    print("All clipping tasks completed successfully!")
    print("================================")

# --- Main script entry point ---
if __name__ == "__main__":
    
    try:
        # --- 1. Configure your paths and variables ---
        
        # !! KEY !!: Replace "Station_Code" with the field name in your shapefile that contains the station ID
        # (e.g., "Name", "ID", "Site_ID", etc.)
        STATION_ID_FIELD = "Station_Co" 

        # Base paths
        buffer_base_path = r"D:\A-Projects\Extreme Precipitation HK Project\HK region shp"
        raster_base_path = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR\Total Landuse"
        output_base_path = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"

        # Year range
        years_range = range(1985, 2025) # 1985 to 2022

        # Buffer configurations (buffer_km, shapefile_name, output_folder_name)
        buffer_configs_list = [
            (1, "stations_1km.shp", "HKO1km"),
            (3, "stations_3km.shp", "HKO3km"),
            (5, "stations_5km.shp", "HKO5km")
        ]
        
        print("Script configuration complete.")
        
        # --- 2. Execute main function ---
        clip_rasters_with_geopandas(
            STATION_ID_FIELD,
            buffer_base_path,
            raster_base_path,
            output_base_path,
            years_range,
            buffer_configs_list
        )

    except Exception as e:
        print(f"\nError: Script execution failed.")
        print(str(e))