import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import cartopy.feature as cfeature
import numpy as np
from matplotlib.patches import FancyArrow

# 設置字體 (學術風格 - 嚴格按照標準)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 24

# --- 添加比例尺函數 (嚴格按照標準) ---
def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=16):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", horizontalalignment='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

# --- 添加指北針函數 (嚴格按照標準) ---
def add_north_arrow(ax, lon, lat, length=0.03, width=0.003, head_width=0.015, head_length=0.015, fontsize=18):
    ax.add_patch(FancyArrow(
        lon, lat, 0, length, 
        width=width, head_width=head_width, head_length=head_length, 
        color='black', transform=ccrs.PlateCarree(), zorder=10
    ))
    ax.text(lon, lat + length + 0.025, 'N', ha='center', va='center', fontsize=fontsize, color='black', transform=ccrs.PlateCarree(), zorder=10)

def get_station_code(filename):
    match = re.search(r'(?i)(?:rf_?|rfhourly)?([A-Z0-9]{2,4})', str(filename))
    if match: return match.group(1).upper()
    return None

def plot_spatial_means(indices_base_path, station_info_path, shapefile_path, output_plot_path):
    print("開始生成 3x3 空間均值分佈圖 (完全對齊標準代碼格式)...")

    indices = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
    
    # --- 1. 載入測站資訊 ---
    try:
        df_locations = pd.read_csv(station_info_path)
        df_locations.rename(columns=lambda x: x.strip(), inplace=True)
        cols_lower = [c.lower() for c in df_locations.columns]
        if 'longitude' not in df_locations.columns and 'lon' in cols_lower:
            df_locations.rename(columns={df_locations.columns[cols_lower.index('lon')]: 'Longitude'}, inplace=True)
        if 'latitude' not in df_locations.columns and 'lat' in cols_lower:
            df_locations.rename(columns={df_locations.columns[cols_lower.index('lat')]: 'Latitude'}, inplace=True)
        df_locations['Station_Code'] = df_locations['Station_Code'].astype(str).str.upper().str.strip()
    except Exception as e:
        print(f"錯誤: 無法讀取測站檔案 '{station_info_path}': {e}")
        return

    # --- 2. 載入 Shapefile 底圖 ---
    try:
        shp_original_crs = ccrs.epsg(3857) 
        shp_reader = shpreader.Reader(shapefile_path)
        land_geometries = list(shp_reader.geometries())
    except Exception as e_shp:
        print(f"嚴重錯誤: 無法載入 Shapefile '{shapefile_path}': {e_shp}")
        return

    # --- 3. 準備畫布 (嚴格按照標準尺寸與排版) ---
    fig = plt.figure(figsize=(20, 15))
    map_projection = ccrs.PlateCarree()
    
    # hspace 設為 0.25 以平衡 20x15 的畫布比例與圖例位置
    gs = fig.add_gridspec(3, 3, wspace=0.1, hspace=0.25) 
    
    extent = [113.8, 114.5, 22.15, 22.6]
    
    # 自訂漸進藍色色碼
    colors = ['#C6DBEF', '#4292C6', '#08306B']

    # --- 4. 迴圈處理 9 個指標 ---
    for i, index_name in enumerate(indices):
        r, c = i // 3, i % 3
        ax = fig.add_subplot(gs[r, c], projection=map_projection)
        
        # 標號 a, b, c (無括號)
        letter = chr(97 + i)

        index_folder = os.path.join(indices_base_path, index_name)
        if not os.path.isdir(index_folder):
            ax.set_visible(False)
            continue
            
        station_means = []
        for station_file in os.listdir(index_folder):
            if not station_file.endswith('.csv'): continue
            station_code = get_station_code(station_file)
            if not station_code: continue
            
            try:
                file_path = os.path.join(index_folder, station_file)
                df_year = pd.read_csv(file_path)
                if index_name in df_year.columns:
                    mean_val = df_year[index_name].mean()
                    station_means.append({'Station_Code': station_code, 'Mean_Value': mean_val})
            except Exception:
                pass
                
        df_mean = pd.DataFrame(station_means)
        if df_mean.empty: continue
        df_plot = pd.merge(df_mean, df_locations[['Station_Code', 'Longitude', 'Latitude']], on='Station_Code', how='inner')
        df_plot = df_plot.dropna(subset=['Mean_Value', 'Longitude', 'Latitude'])

        try:
            df_plot['Category'], bins = pd.qcut(df_plot['Mean_Value'], q=3, retbins=True, duplicates='drop')
        except ValueError:
            df_plot['Category'], bins = pd.cut(df_plot['Mean_Value'], bins=3, retbins=True)

        # 底圖：透明底色(none)，黑色外框，粗細與標準統一 (0.5)
        land_feature = cfeature.ShapelyFeature(land_geometries, shp_original_crs, edgecolor='black', facecolor='none', linewidth=0.5)
        ax.set_extent(extent, crs=map_projection)
        ax.add_feature(land_feature, zorder=2)

        legend_handles = []
        categories = df_plot['Category'].cat.categories
        for j, cat in enumerate(categories):
            subset = df_plot[df_plot['Category'] == cat]
            label_text = f"{bins[j]:.1f} - {bins[j+1]:.1f}"
            
            # 點大小(s=120) 與外框線粗細(0.5) 貼近標準
            scatter = ax.scatter(subset['Longitude'], subset['Latitude'], 
                                 color=colors[j], s=120, alpha=0.9, edgecolors='black', 
                                 linewidth=0.5, label=label_text, transform=map_projection, zorder=5)
            legend_handles.append(scatter)

        # 標題嚴格按照標準 (fontsize=20, fontweight='bold')
        ax.set_title(letter, loc='left', fontsize=20, fontweight='bold')
        ax.set_title(index_name, loc='center', fontsize=20, fontweight='bold')
        
        # 圖例放在正下方，移除外框
        ax.legend(handles=legend_handles, 
                  loc='upper center', bbox_to_anchor=(0.5, -0.05), 
                  ncol=3, fontsize=12, frameon=False, columnspacing=1.0, handletextpad=0.2)

        # 網格線嚴格按照標準 (linewidth=0.1, alpha=0.3)
        gl = ax.gridlines(draw_labels=True, linewidth=0.1, color='gray', alpha=0.3, linestyle='--')
        gl.top_labels = False; gl.right_labels = False
        gl.left_labels = (c == 0); gl.bottom_labels = (r == 2)
        gl.xlabel_style = {'size': 14}
        gl.ylabel_style = {'size': 14}

        # 添加地圖要素 (嚴格按照標準中的經緯度位置)
        add_north_arrow(ax, lon=113.84, lat=22.50) # 左上角
        add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10) # 右下角

    fig.subplots_adjust(bottom=0.1, top=0.9, left=0.08, right=0.95)
    
    try:
        plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
        print(f"\n成功儲存空間均值分佈圖至: {output_plot_path}")
    except Exception as e:
        print(f"儲存圖片失敗: {e}")
    finally:
        plt.close(fig)

if __name__ == "__main__":
    indices_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"
    station_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
    hksar_shapefile = r"D:\A-Projects\Extreme Precipitation HK Project\HKSAR_boundary\HKSAR.shp"
    output_plot_file = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Spatial_Mean_Indices.jpg"
    
    if not os.path.exists(indices_dir) or not os.path.exists(station_file) or not os.path.exists(hksar_shapefile):
        print("錯誤: 找不到輸入資料路徑，請檢查上方 3 個輸入路徑設定是否正確。")
    else:
        plot_spatial_means(indices_dir, station_file, hksar_shapefile, output_plot_file)