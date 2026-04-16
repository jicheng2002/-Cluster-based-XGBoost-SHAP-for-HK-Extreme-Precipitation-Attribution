import os
import rasterio
import pandas as pd
import numpy as np
from scipy.ndimage import label  # 導入 SciPy 的斑塊標記功能
import time

def analyze_metrics_with_numpy():
    """
    使用 Rasterio, NumPy 和 SciPy 高速批量計算景觀格局指數
    (已更新，修復了 NoData 為 None 的 TIF 文件的錯誤)
    """
    
    # --- 1. 配置您的路徑和變量 ---
    
    # 包含 "HKO1km_binary", "HKO3km_binary", "HKO5km_binary" 的路徑
    BINARY_RASTER_PATH = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"
    
    # 包含 "HKO1km", "HKO3km", "HKO5km" (原始裁切 TIFs) 的路徑
    ORIGINAL_RASTER_PATH = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"
    
    # 最終合併的 CSV 保存路徑
    OUTPUT_CSV_PATH = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR"
    
    # 年份範圍
    YEARS_TO_RUN = range(1985, 2025) # 1985 到 2022
    
    # (原始文件夾, 二值化文件夾, 緩衝區公里數)
    FOLDER_CONFIGS = [
        ("HKO1km", "HKO1km_binary", 1),
        ("HKO3km", "HKO3km_binary", 3),
        ("HKO5km", "HKO5km_binary", 5)
    ]
    
    # 二值化文件中代表 "城市" 的像素值
    URBAN_PIXEL_VALUE = 1
    NON_URBAN_PIXEL_VALUE = 0

    all_results = []
    start_time = time.time()
    print("Starting batch analysis with NumPy/SciPy (including LPI, PLADJ)...")
        
    for original_folder, binary_folder, buffer_km in FOLDER_CONFIGS:
        
        binary_dir = os.path.join(BINARY_RASTER_PATH, binary_folder)
        original_dir = os.path.join(ORIGINAL_RASTER_PATH, original_folder)
        
        if not os.path.isdir(binary_dir) or not os.path.isdir(original_dir):
            print(f"Warning: Folders not found for {binary_folder} or {original_folder}. Skipping.")
            continue
            
        print(f"\n--- Processing {buffer_km}km buffer ---")
        
        tif_files = [f for f in os.listdir(binary_dir) if f.endswith('.tif')]
        
        for i, tif_name in enumerate(tif_files):
            
            try:
                parts = tif_name.replace(f"_{buffer_km}km", "").replace(".tif", "").rsplit('_', 1)
                station_id = parts[0]
                year = int(parts[1])
            except Exception as e:
                print(f"  Skipping file with unexpected name: {tif_name} ({e})")
                continue
            
            binary_raster_path = os.path.join(binary_dir, tif_name)
            original_raster_path = os.path.join(original_dir, tif_name)

            if not os.path.exists(original_raster_path):
                print(f"  Warning: Missing original raster for {tif_name}. Skipping SE calculation.")
                continue

            # --- 初始化所有指標 ---
            ur = 0.0
            pd_metric = 0.0
            se = 0.0
            lpi = 0.0
            pladj = 0.0

            # --- B. 計算 UR, PD, LPI, PLADJ (使用二值化柵格) ---
            try:
                with rasterio.open(binary_raster_path) as src:
                    data = src.read(1)
                    nodata_val = src.nodata
                    
                    # 獲取像元大小
                    cell_area_m2 = src.transform[0] * (-src.transform[4])
                    
                    # --- FIX: 建立一個統一的有效像素 (is_valid) 遮罩 ---
                    has_nodata = nodata_val is not None
                    if has_nodata:
                        is_valid = (data != nodata_val)
                    else:
                        # 如果沒有設定 nodata, 檢查是否為浮點數的 NaN
                        if np.issubdtype(data.dtype, np.floating):
                            is_valid = ~np.isnan(data)
                        else:
                            # 如果是整數且無 nodata, 假定全部有效
                            is_valid = np.full_like(data, True, dtype=bool)
                    # --- END: 統一遮罩 ---

                    # --- FIX: 計算 PLADJ (Percentage of Like Adjacencies, 4-way) ---
                    try:
                        is_urban = (data == URBAN_PIXEL_VALUE)
                        focal_is_urban_and_valid = is_urban & is_valid
                        
                        total_adjacencies = 0
                        total_like_adjacencies = 0
                        
                        # 檢查 4 個方向 (上, 下, 左, 右)
                        for (axis, shift) in [(0, 1), (0, -1), (1, 1), (1, -1)]:
                            
                            # 1. 創建鄰居數據陣列 (默認為非城市值)
                            neighbor_data = np.full_like(data, NON_URBAN_PIXEL_VALUE)
                            # 2. 創建鄰居有效性遮罩 (默認為無效 False)
                            neighbor_valid = np.full_like(data, False, dtype=bool)

                            # 3. 從移位的 'data' 和 'is_valid' 陣列中填充數據和遮罩
                            if axis == 0 and shift == 1: # 檢查 "UP" (向上移動)
                                neighbor_data[1:, :] = data[:-1, :]
                                neighbor_valid[1:, :] = is_valid[:-1, :]
                            elif axis == 0 and shift == -1: # 檢查 "DOWN" (向下移動)
                                neighbor_data[:-1, :] = data[1:, :]
                                neighbor_valid[:-1, :] = is_valid[1:, :]
                            elif axis == 1 and shift == 1: # 檢查 "LEFT" (向左移動)
                                neighbor_data[:, 1:] = data[:, :-1]
                                neighbor_valid[:, 1:] = is_valid[:, :-1]
                            elif axis == 1 and shift == -1: # 檢查 "RIGHT" (向右移動)
                                neighbor_data[:, :-1] = data[:, 1:]
                                neighbor_valid[:, :-1] = is_valid[:, 1:]

                            neighbor_is_urban = (neighbor_data == URBAN_PIXEL_VALUE)
                            
                            # 累加總鄰接數 (焦點為城市 & 鄰居有效)
                            total_adjacencies += np.sum(focal_is_urban_and_valid & neighbor_valid)
                            
                            # 累加同類鄰接數 (焦點為城市 & 鄰居有效 & 鄰居為城市)
                            total_like_adjacencies += np.sum(focal_is_urban_and_valid & neighbor_valid & neighbor_is_urban)

                        if total_adjacencies > 0:
                            pladj = (total_like_adjacencies / total_adjacencies) * 100
                        
                    except Exception as e:
                         print(f"   Error calculating PLADJ for {tif_name}: {e}")
                    # --- END: PLADJ ---


                    # --- 現有的 UR 和 PD 計算 (已更新為使用 is_valid 遮罩) ---
                    
                    # 過濾掉 NoData 像素
                    valid_pixels = data[is_valid] # <--- FIX
                    
                    count_1 = np.sum(valid_pixels == URBAN_PIXEL_VALUE)
                    count_0 = np.sum(valid_pixels == NON_URBAN_PIXEL_VALUE)
                    
                    total_pixels_binary = valid_pixels.size # <--- FIX
                    
                    if total_pixels_binary > 0:
                        # 計算 UR
                        ur = (count_1 / total_pixels_binary) * 100
                        
                        # 總面積 (公頃)
                        total_area_ha = (total_pixels_binary * cell_area_m2) / 10000.0
                        
                        if count_1 > 0 and total_area_ha > 0:
                            # 僅對城市像素 (1) 進行斑塊分析
                            # 必須使用 2D 遮罩，確保 NoData 區域 (False) 不會被標記
                            urban_pixels = (data == URBAN_PIXEL_VALUE) & is_valid # <--- FIX
                            
                            # 'structure' 決定連接性 (8-way)
                            structure = np.ones((3, 3))
                            labeled_array, num_patches = label(urban_pixels, structure=structure)
                            
                            # 計算 PD
                            pd_metric = num_patches / total_area_ha
                            
                            # --- 計算 LPI (Largest Patch Index) ---
                            if num_patches > 0:
                                patch_sizes_pixels = np.bincount(labeled_array.ravel())[1:]
                                
                                # (最大斑塊的像元數 / 總有效像元數) * 100
                                lpi = (np.max(patch_sizes_pixels) / total_pixels_binary) * 100
                            # --- END: LPI ---
                            
            except Exception as e:
                print(f"  Error calculating UR/PD/LPI for {tif_name}: {e}")

            # --- D. 計算 SE (使用原始柵格) ---
            try:
                with rasterio.open(original_raster_path) as src:
                    data = src.read(1)
                    nodata_val = src.nodata
                    
                    # --- FIX: 建立一個統一的有效像素 (is_valid) 遮罩 ---
                    has_nodata = nodata_val is not None
                    if has_nodata:
                        is_valid = (data != nodata_val)
                    else:
                        if np.issubdtype(data.dtype, np.floating):
                            is_valid = ~np.isnan(data)
                        else:
                            is_valid = np.full_like(data, True, dtype=bool)
                    # --- END: 統一遮罩 ---
                    
                    valid_pixels = data[is_valid] # <--- FIX
                    
                    if valid_pixels.size > 0:
                        # 獲取所有類別的值和對應的像素數
                        unique_values, counts = np.unique(valid_pixels, return_counts=True)
                        
                        total_pixels_original = np.sum(counts)
                        
                        if total_pixels_original > 0:
                            proportions = counts / total_pixels_original
                            m = len(proportions)
                            
                            if m > 1:
                                shannon_diversity = -np.sum(proportions * np.log(proportions))
                                se = shannon_diversity / np.log(m)
                                
            except Exception as e:
                print(f"  Error calculating SE for {tif_name}: {e}")

            # --- E. 匯總結果 (已更新) ---
            all_results.append({
                "Station_Code": station_id,
                "Year": year,
                "Buffer_km": buffer_km,
                "UR": ur,
                "PD": pd_metric,
                "SE": se,
                "LPI": lpi,
                "PLADJ": pladj
            })

            if (i + 1) % 100 == 0:
                print(f"  ... processed {i + 1} / {len(tif_files)} files in {binary_folder}")

    print(f"--- Finished {buffer_km}km buffer ---")

    # --- 4. 合併並保存 ---
    print("\n--- Part 3: Merging all metrics and saving ---")
    
    final_df = pd.DataFrame(all_results)
    
    # 排序以方便查看
    final_df = final_df.sort_values(by=["Station_Code", "Year", "Buffer_km"])
    
    # 保存為單一的 CSV 文件
    output_csv_path = os.path.join(OUTPUT_CSV_PATH, "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
    final_df.to_csv(output_csv_path, index=False)
    
    end_time = time.time()
    
    print("\n================================")
    print(f"Success! All metrics saved to: {output_csv_path}")
    print(f"Total rows in final file: {len(final_df)}")
    print(f"Total execution time: {(end_time - start_time):.2f} seconds") 
    print("================================")

# --- 執行函數 ---
if __name__ == "__main__":
    analyze_metrics_with_numpy()