# import pandas as pd
# import matplotlib.pyplot as plt
# import cartopy.crs as ccrs
# import cartopy.io.shapereader as shpreader
# import cartopy.feature as cfeature
# import os
# import glob
# import warnings

# # 忽略警告
# warnings.filterwarnings("ignore")

# # --- 1. 設置路徑 ---
# station_info_path = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
# data_root_dir = r"D:\A-Projects\Extreme Precipitation HK Project\HKO_Official_Met_Data"
# shapefile_path = r"D:\A-Projects\Extreme Precipitation HK Project\HKSAR_boundary\HKSAR.shp"

# # --- 2. 優化後的讀取函數 (針對英文格式) ---

# def check_year_coverage(file_path, start_year, end_year):
#     """
#     針對新的英文格式數據進行檢查
#     預期表頭包含: Year, Month, Day, Value
#     """
#     try:
#         # 嘗試直接讀取，默認 header=0 (第一行)
#         # 使用 usecols 只讀取 'Year' 列，大幅提升速度
#         # 但為了保險（防止列名大小寫不同），我們先讀取 header
#         df_header = pd.read_csv(file_path, nrows=1)
        
#         # 找出年份列的準確名稱 (Year, year, YEAR 等)
#         year_col_name = None
#         for col in df_header.columns:
#             if col.strip().lower() == 'year':
#                 year_col_name = col
#                 break
        
#         if year_col_name is None:
#             # 如果第一行沒找到 Year，可能還是有 Metadata，嘗試跳過幾行找 Header
#             # 這是為了保險起見的備用邏輯
#             with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
#                 lines = [next(f) for _ in range(20)]
            
#             header_row = -1
#             for i, line in enumerate(lines):
#                 if 'year' in line.lower() and ('month' in line.lower() or 'day' in line.lower()):
#                     header_row = i
#                     break
            
#             if header_row != -1:
#                 df = pd.read_csv(file_path, header=header_row, usecols=lambda x: x.lower().strip() == 'year')
#                 # 重命名列以便統一處理
#                 df.columns = ['Year']
#                 year_col_name = 'Year'
#             else:
#                 return False

#         else:
#             # 正常讀取
#             df = pd.read_csv(file_path, usecols=[year_col_name])

#         # 確保數據是數字
#         years = pd.to_numeric(df[year_col_name], errors='coerce').dropna()
        
#         if years.empty:
#             return False
            
#         # 檢查是否有數據落在指定區間內
#         has_data = ((years >= start_year) & (years <= end_year)).any()
#         return has_data

#     except Exception as e:
#         # print(f"讀取錯誤 {os.path.basename(file_path)}: {e}")
#         return False

# def get_valid_stations_by_period(folder_name, start_year, end_year):
#     target_dir = os.path.join(data_root_dir, folder_name)
#     if not os.path.exists(target_dir):
#         return []
    
#     files = glob.glob(os.path.join(target_dir, "*.csv"))
#     valid_codes = []
    
#     # 顯示進度
#     print(f"  正在處理 {folder_name} ({start_year}-{end_year})...")
    
#     for f in files:
#         filename = os.path.basename(f)
#         try:
#             # 假設文件名格式為 CODE_xxxxx.csv
#             code = filename.split('_')[0]
#             if check_year_coverage(f, start_year, end_year):
#                 valid_codes.append(code)
#         except:
#             pass
            
#     count = len(list(set(valid_codes)))
#     print(f"    -> 找到 {count} 個有效站點")
#     return list(set(valid_codes))

# # --- 3. 讀取站點坐標 ---
# try:
#     df_info = pd.read_csv(station_info_path)
#     # 確保格式一致
#     df_info['Station_Code'] = df_info['Station_Code'].astype(str).str.strip()
#     print(f"已讀取站點庫: {len(df_info)} 個站點")
# except Exception as e:
#     print(f"站點表讀取失敗: {e}")
#     exit()

# # --- 4. 繪圖配置 ---
# variables = {
#     'Wind': ('Wind Speed', '#1f77b4'),
#     'Temperature': ('Temperature', '#d62728'),
#     'Humidity': ('Humidity', '#2ca02c'),
#     'Pressure': ('Pressure (MSLP)', '#9467bd')
# }
# time_periods = [("2005-2015", 2005, 2015), ("2015-2025", 2015, 2025)]

# # --- 5. 繪圖循環 ---
# plt.rcParams['font.family'] = 'Arial'
# fig, axes = plt.subplots(4, 2, figsize=(14, 20), subplot_kw={'projection': ccrs.PlateCarree()})
# extent = [113.8, 114.5, 22.13, 22.6]

# try:
#     shp_reader = shpreader.Reader(shapefile_path)
#     land_geometries = list(shp_reader.geometries())
#     land_feature = cfeature.ShapelyFeature(land_geometries, ccrs.PlateCarree(),
#                                          facecolor='#f0f0f0', edgecolor='gray', linewidth=0.5)
# except:
#     land_feature = None
#     print("注意：未找到 Shapefile，將使用默認地圖")

# for i, (folder, (var_name, color)) in enumerate(variables.items()):
#     for j, (period_name, start_y, end_y) in enumerate(time_periods):
#         ax = axes[i, j]
#         ax.set_extent(extent)
        
#         # 添加地圖底圖
#         if land_feature:
#             ax.add_feature(land_feature, zorder=1)
#         else:
#             ax.coastlines(resolution='10m')
#             ax.add_feature(cfeature.LAND, facecolor='#f0f0f0')
#         ax.add_feature(cfeature.OCEAN, facecolor='#cceeff')

#         # 獲取有效站點數據
#         found_codes = get_valid_stations_by_period(folder, start_y, end_y)
#         valid_stations = df_info[df_info['Station_Code'].isin(found_codes)]
#         count = len(valid_stations)
        
#         # 1. 繪製無數據站點 (灰色底)
#         ax.scatter(df_info['Longitude'], df_info['Latitude'], c='lightgray', s=15, alpha=0.4, label='No Data')
        
#         # 2. 繪製有效站點
#         if count > 0:
#             ax.scatter(valid_stations['Longitude'], valid_stations['Latitude'],
#                        c=color, s=60, edgecolors='white', linewidth=0.8, 
#                        label=f'Valid ({count})', zorder=5)
        
#         # 3. 標題與標籤
#         title_prefix = f"{var_name}" if j == 0 else ""
#         ax.set_title(f"{title_prefix} {period_name}\n(n={count})", fontsize=11, fontweight='bold' if j==0 else 'normal')
        
#         if count > 0:
#             ax.legend(loc='lower right', prop={'size': 8}, fancybox=True, framealpha=0.9)
            
#         ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5, x_inline=False, y_inline=False, color='gray')

# plt.suptitle('Actual Data Availability: 2005-2025 (English Dataset)', fontsize=18, fontweight='bold', y=0.93)

# save_path = os.path.join(data_root_dir, "Data_Availability_English.png")
# plt.savefig(save_path, dpi=300, bbox_inches='tight')
# print(f"\n全部完成！圖像已保存至: {save_path}")
# plt.show()
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import cartopy.feature as cfeature
import os
import glob
import warnings

# 忽略警告
warnings.filterwarnings("ignore")

# --- 0. 設置 (學術風格) ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 14

# --- 1. 路徑設置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"

# A. 理論上的 49 個站點 (目標文件夾: rf_CODE_hourly.csv)
theoretical_dir = os.path.join(base_dir, "Precipitation", "HKO-data-CSV")

# B. 實際下載成功的 35 個站點 (新數據文件夾: CODE_Name_...csv)
downloaded_dir = os.path.join(base_dir, "Precipitation", "Daily_Update_2023_2025")

# C. 站點坐標表
station_info_path = os.path.join(base_dir, "Precipitation", "station_table_a_full.csv")

# D. 地圖底圖
shapefile_path = os.path.join(base_dir, "HKSAR_boundary", "HKSAR.shp")

# --- 2. 數據處理函數 ---

def get_codes_from_folder(folder_path):
    """
    智能從文件名提取站點代碼
    兼容兩種格式:
    1. rf_HKO_hourly.csv  -> 提取 HKO
    2. HKO_HongKong...csv -> 提取 HKO
    """
    if not os.path.exists(folder_path):
        print(f"錯誤：找不到文件夾 {folder_path}")
        return set()
    
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    codes = set()
    
    for f in csv_files:
        filename = os.path.basename(f)
        parts = filename.split('_')
        
        # [關鍵修改] 判斷文件名格式
        if len(parts) > 1:
            if parts[0].lower() == 'rf': 
                # 格式: rf_BRI_hourly.csv -> 取 parts[1]
                code = parts[1]
            else:
                # 格式: HKO_Name_...csv -> 取 parts[0]
                code = parts[0]
            
            # 統一轉為大寫以防萬一
            codes.add(code.upper())
            
    return codes

def prepare_plot_data():
    # 1. 獲取代碼列表
    theoretical_codes = get_codes_from_folder(theoretical_dir)
    downloaded_codes = get_codes_from_folder(downloaded_dir)
    
    print(f"理論目標站點數 (從文件名提取): {len(theoretical_codes)}")
    # print(f"理論站點列表: {list(theoretical_codes)[:5]}...") # 調試用
    
    print(f"實際下載站點數 (從文件名提取): {len(downloaded_codes)}")
    # print(f"下載站點列表: {list(downloaded_codes)[:5]}...") # 調試用
    
    # 2. 區分成功與失敗
    # 下載成功的 = 理論庫 和 下載庫 的交集
    # 失敗的 = 理論庫 中有，但 下載庫 中沒有的
    success_codes = theoretical_codes.intersection(downloaded_codes)
    failed_codes = theoretical_codes - downloaded_codes
    
    print(f"-> 成功匹配 (Blue): {len(success_codes)}")
    print(f"-> 下載失敗/缺失 (Red): {len(failed_codes)}")

    # 3. 讀取坐標
    if not os.path.exists(station_info_path):
        print(f"錯誤：找不到坐標表 {station_info_path}")
        return None, None
        
    df_loc = pd.read_csv(station_info_path)
    df_loc.columns = df_loc.columns.str.strip()
    
    # 統一列名並轉大寫
    if 'Station_Code' not in df_loc.columns:
        for col in df_loc.columns:
            if col.lower() in ['station', 'code', 'id']:
                df_loc.rename(columns={col: 'Station_Code'}, inplace=True)
                break
    
    # 確保坐標表中的代碼也是大寫，方便匹配
    df_loc['Station_Code'] = df_loc['Station_Code'].astype(str).str.upper()
    
    # 4. 匹配坐標
    df_success = df_loc[df_loc['Station_Code'].isin(success_codes)]
    df_failed = df_loc[df_loc['Station_Code'].isin(failed_codes)]
    
    return df_success, df_failed

# --- 3. 繪圖函數 ---

def plot_comparison_map(df_success, df_failed):
    # 定義投影
    map_proj = ccrs.PlateCarree()
    
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': map_proj})
    
    # 設置範圍 (聚焦香港)
    extent = [113.8, 114.5, 22.15, 22.6]
    ax.set_extent(extent)
    
    # 1. 加載底圖
    try:
        shp_reader = shpreader.Reader(shapefile_path)
        land_feature = cfeature.ShapelyFeature(shp_reader.geometries(), ccrs.epsg(3857),
                                             facecolor='#F5F5F5', edgecolor='black', linewidth=0.8)
        ax.add_feature(land_feature, zorder=1)
    except:
        ax.coastlines(resolution='10m')
        ax.add_feature(cfeature.LAND, facecolor='#F5F5F5')

    ax.add_feature(cfeature.OCEAN, facecolor='#CCEEFF', zorder=0)
    ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5, color='gray', zorder=2)

    # 2. 繪製失敗的站點 (紅色)
    if not df_failed.empty:
        ax.scatter(df_failed['Longitude'], df_failed['Latitude'],
                   c='#d62728',       # 紅色
                   s=100, 
                   marker='X',        # 叉號
                   label=f'Missing / Failed (N={len(df_failed)})',
                   transform=map_proj, 
                   zorder=4)
        
        # 標註失敗的站點代碼
        for _, row in df_failed.iterrows():
            ax.text(row['Longitude'], row['Latitude'] + 0.005, 
                    row['Station_Code'], 
                    transform=map_proj, 
                    fontsize=9, color='#d62728', fontweight='bold', zorder=6)

    # 3. 繪製成功的站點 (藍色)
    if not df_success.empty:
        ax.scatter(df_success['Longitude'], df_success['Latitude'],
                   c='#1f77b4',       # 藍色
                   s=150, 
                   edgecolors='white',
                   linewidth=1.5,
                   label=f'Successfully Downloaded (N={len(df_success)})',
                   transform=map_proj, 
                   zorder=5)

    # 4. 裝飾
    plt.legend(loc='lower right', frameon=True, framealpha=0.9, fontsize=12)
    plt.title(f"Data Availability Comparison (2023-2025)\nTarget: {len(df_success)+len(df_failed)} Stations | Success: {len(df_success)} | Missing: {len(df_failed)}", 
              fontsize=16, fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.show()

# --- 主程序 ---
if __name__ == "__main__":
    print("正在對比站點數據 (修正文件名解析)...")
    df_good, df_bad = prepare_plot_data()
    
    if df_good is not None:
        plot_comparison_map(df_good, df_bad)