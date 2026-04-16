import xarray as xr
import os

def download_oisst_hk_monthly_direct(start_year, end_year, output_dir):
    """
    直接連接 NOAA 的月平均彙總文件 (sst.mon.mean.nc)
    一次性切取香港區域 + 指定年份範圍的數據
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # --- 1. 定位官方月平均文件 ---
    # 根據您的截圖，這是單一文件，包含所有年份
    file_url = "https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.mon.mean.nc"
    
    # 香港範圍
    hk_lat = slice(20, 25)
    hk_lon = slice(110, 116)
    
    # 時間範圍 (轉換為字串格式)
    time_slice = slice(f'{start_year}-01-01', f'{end_year}-12-31')
    
    output_filename = f"HK_SST_Monthly_Direct_{start_year}_{end_year}.nc"
    output_path = os.path.join(output_dir, output_filename)

    print(f"目標文件: {file_url}")
    print(f"正在提取: 香港區域 ({start_year}-{end_year})...")
    print("-" * 50)

    try:
        # 連接遠端數據集
        ds = xr.open_dataset(file_url)
        
        # --- 2. 雙重切片：空間 (Lat/Lon) + 時間 (Time) ---
        # 這裡一次性完成所有篩選
        subset = ds['sst'].sel(
            lat=hk_lat, 
            lon=hk_lon, 
            time=time_slice
        )
        
        print(f"選取範圍完成，準備下載...")
        print(f"數據維度: {subset.sizes} (預計約 492 個月)")
        
        # --- 3. 下載並存檔 ---
        # 這一步會觸發下載，因為我們切得很小，速度會非常快
        subset.to_netcdf(output_path)
        
        print(f"下載成功！")
        print(f"文件路徑: {output_path}")
        
        ds.close()

    except Exception as e:
        print(f"發生錯誤: {e}")

# --- 執行 ---
TARGET_DIR = r"D:\A-Projects\Extreme Precipitation HK Project\OISST\Monthly_Data"
download_oisst_hk_monthly_direct(1985, 2025, TARGET_DIR)