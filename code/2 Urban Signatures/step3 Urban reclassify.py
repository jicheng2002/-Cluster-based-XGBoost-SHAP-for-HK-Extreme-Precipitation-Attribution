import os
import rasterio
import numpy as np

def batch_reclassify_rasters(source_base_path, output_base_path, folder_configs, urban_value=8):
    """
    Batch reclassifies rasters to a binary format (Urban=1, Non-Urban=0).

    Args:
        source_base_path (str): The base directory containing the clipped raster folders.
        output_base_path (str): The base directory where new binary folders will be created.
        folder_configs (list): A list of tuples, e.g., [("HKO1km", "HKO1km_binary"), ...]
        urban_value (int): The pixel value representing urban/impervious surfaces.
    """
    print("Script started: Batch Reclassification...")
    
    # Define the new values
    new_urban_value = 1
    new_non_urban_value = 0

    # Loop 1: Iterate through folder configurations (HKO1km, HKO3km, HKO5km)
    for source_folder, output_folder in folder_configs:
        
        source_dir = os.path.join(source_base_path, source_folder)
        output_dir = os.path.join(output_base_path, output_folder)
        
        # Create the new binary output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        if not os.path.isdir(source_dir):
            print(f"Warning: Source folder not found: {source_dir}. Skipping.")
            continue
            
        print(f"\n--- Processing folder: {source_folder} ---")
        
        # Get a list of all TIF files in the source directory
        try:
            tif_files = [f for f in os.listdir(source_dir) if f.endswith('.tif')]
            if not tif_files:
                print(f"  No .tif files found in {source_dir}.")
                continue
            print(f"  Found {len(tif_files)} rasters to reclassify.")
        except Exception as e:
            print(f"  Error reading source directory {source_dir}: {e}")
            continue

        # Loop 2: Iterate through each TIF file in the folder
        for i, tif_name in enumerate(tif_files):
            input_tif_path = os.path.join(source_dir, tif_name)
            output_tif_path = os.path.join(output_dir, tif_name) # Save with the same name
            
            # Optional: Skip if the file already exists in the output
            if os.path.exists(output_tif_path):
                # print(f"  Skipping {tif_name}, already reclassified.")
                continue

            try:
                # Open the source raster
                with rasterio.open(input_tif_path) as src:
                    # Read the data into a numpy array
                    data = src.read(1)
                    # Copy the metadata
                    meta = src.meta.copy()
                    
                    # --- Core Reclassification ---
                    # 1. Create a new array filled with the 'non-urban' value (0)
                    reclassified_data = np.full(data.shape, new_non_urban_value, dtype='uint8')
                    
                    # 2. Where the original data matches the urban_value (8), set to 'urban' (1)
                    reclassified_data[data == urban_value] = new_urban_value
                    # -----------------------------
                    
                    # Update metadata for the output binary raster
                    meta.update(
                        dtype='uint8',       # Use 8-bit integer for binary data (saves space)
                        count=1,
                        compress='lzw',      # Add compression
                        nodata=None          # We are using 0 as a valid value
                    )
                    
                    # Save the reclassified array as a new TIF file
                    with rasterio.open(output_tif_path, 'w', **meta) as dest:
                        dest.write(reclassified_data, 1)

                if (i + 1) % 100 == 0:
                     print(f"  ... reclassified {i + 1} / {len(tif_files)} files")

            except Exception as e:
                print(f"  Error processing {tif_name}: {e}")
        
        print(f"  Finished processing folder: {source_folder}")

    print("\n================================")
    print("All reclassification tasks completed successfully!")
    print("================================")

# --- Main script entry point ---
if __name__ == "__main__":
    
    # 1. Define the base path for your clipped rasters
    source_path = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"
    
    # 2. Define the base path for your new binary rasters
    #    (Can be the same as the source path)
    output_path = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"

    # 3. Define the source folders and their corresponding new output folders
    #    (Source Folder, New Output Folder)
    folder_configurations = [
        ("HKO1km", "HKO1km_binary"),
        ("HKO3km", "HKO3km_binary"),
        ("HKO5km", "HKO5km_binary")
    ]
    
    # 4. Specify the value of your impervious surface (Urban)
    impervious_value = 8
    
    # Run the reclassification function
    batch_reclassify_rasters(
        source_path, 
        output_path, 
        folder_configurations, 
        urban_value=impervious_value
    )