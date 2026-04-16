import xarray as xr
import pandas as pd
import numpy as np
import os
from scipy.spatial import cKDTree

def haversine_dist(lat1, lon1, lat2, lon2):
    """計算兩點間的地球表面距離 (km)"""
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2) * np.sin(dlambda/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def extract_valid_ocean_sst(nc_path, station_csv_path, output_dir):
    """
    針對 station_table_effective.csv 提取最近有效海洋點的 SST
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"1. 正在讀取 NetCDF 數據: {nc_path}")
    ds = xr.open_dataset(nc_path)
    
    # 讀取站點表 (使用新路徑)
    print(f"2. 正在讀取站點表: {station_csv_path}")
    try:
        df_stations = pd.read_csv(station_csv_path)
    except UnicodeDecodeError:
        df_stations = pd.read_csv(station_csv_path, encoding='gbk')
    
    # 清理列名 (去除空格)
    df_stations.columns = [c.strip() for c in df_stations.columns]
    print(f"   -> 共讀取到 {len(df_stations)} 個有效站點")
    
    # --- 第一步：構建有效海洋點索引 (KDTree) ---
    print("3. 正在構建海洋網格索引 (過濾陸地)...")
    
    # 算時間平均來找陸地 (NaN)
    mask_grid = ds['sst'].mean(dim='time')
    stacked = mask_grid.stack(z=('lat', 'lon'))
    valid_points = stacked[stacked.notnull()] # 只保留非空值 (海洋)
    
    ocean_lats = valid_points['lat'].values
    ocean_lons = valid_points['lon'].values
    ocean_coords = np.column_stack((ocean_lats, ocean_lons))
    
    # 構建 KDTree
    tree = cKDTree(ocean_coords)
    print(f"   -> 有效海洋網格點數量: {len(ocean_coords)}")

    # --- 第二步：為每個站點尋找最近的有效海洋點 ---
    print("4. 正在匹配站點至最近海洋點...")
    
    station_lats = df_stations['Latitude'].values
    station_lons = df_stations['Longitude'].values
    station_coords = np.column_stack((station_lats, station_lons))
    
    # 查詢最近的 1 個點
    dists_deg, indices = tree.query(station_coords, k=1)
    
    matched_lats = ocean_lats[indices]
    matched_lons = ocean_lons[indices]
    
    # 計算距離並存入 DataFrame
    dist_km = haversine_dist(station_lats, station_lons, matched_lats, matched_lons)
    df_stations['Ocean_Grid_Lat'] = matched_lats
    df_stations['Ocean_Grid_Lon'] = matched_lons
    df_stations['Distance_to_Ocean_km'] = np.round(dist_km, 2)
    
    print("   -> 站點匹配範例 (前3個):")
    print(df_stations[['Station_Name', 'Distance_to_Ocean_km']].head(3))

    # --- 第三步：穩定的數據提取循環 (避免廣播錯誤) ---
    print("5. 正在提取數據 (逐站處理)...")
    
    all_stations_yearly_sst = [] # 結構: [站點1的時間序列, 站點2的時間序列, ...]

    for i in range(len(df_stations)):
        lat = matched_lats[i]
        lon = matched_lons[i]
        
        # 提取該網格點的所有時間數據
        single_point_sst = ds['sst'].sel(lat=lat, lon=lon, method='nearest')
        
        # 使用 '1YE' (Year End) 計算年均溫
        yearly_mean = single_point_sst.resample(time='1YE').mean()
        
        # 將結果存起來
        all_stations_yearly_sst.append(yearly_mean)

    # 將列表合併為一個二維 DataArray (Station x Year)
    sst_matrix = xr.concat(all_stations_yearly_sst, dim='station')
    
    # 獲取年份列表
    years = sst_matrix['time'].dt.year.values
    
    print(f"   -> 提取完成，數據維度: {sst_matrix.shape}")

    # --- 第四步：按年輸出 CSV ---
    print("6. 正在輸出年度 CSV 文件...")
    print("-" * 50)
    
    for yr_idx, year in enumerate(years):
        # 獲取該年所有站點的溫度
        data_year = sst_matrix.isel(time=yr_idx).values
        
        # 準備輸出表
        df_out = df_stations.copy()
        df_out['Year'] = int(year)
        df_out['Annual_SST'] = np.round(data_year, 4)
        
        out_filename = f"HK_Stations_SST_{year}.csv"
        out_path = os.path.join(output_dir, out_filename)
        
        df_out.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"[{year}] 已保存")

    ds.close()
    print("-" * 50)
    print(f"全部任務完成！文件位於: {output_dir}")

# ==========================================
# 參數設置
# ==========================================
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"

# NetCDF 文件路徑 (維持不變)
NC_FILE = os.path.join(BASE_DIR, "OISST", "Monthly_Data", "HK_SST_Monthly_Direct_1985_2025.nc")

# 站點文件路徑 (已更新為 effective)
STATION_FILE = os.path.join(BASE_DIR, "Precipitation", "station_table_effective.csv")

# 輸出路徑
OUTPUT_DIR = os.path.join(BASE_DIR, "OISST", "Station_SST_Yearly_Effective")

# 執行
if os.path.exists(NC_FILE) and os.path.exists(STATION_FILE):
    extract_valid_ocean_sst(NC_FILE, STATION_FILE, OUTPUT_DIR)
else:
    print("錯誤：找不到 NetCDF 文件或站點 CSV 文件，請檢查路徑。")