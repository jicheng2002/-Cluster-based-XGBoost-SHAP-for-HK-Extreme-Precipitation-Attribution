import os
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import cartopy.feature as cfeature
import re
import numpy as np
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrow 

# 設置字體 (學術風格)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 24

# --- 添加比例尺函數 ---
def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=16):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", horizontalalignment='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

# --- 添加指北針函數 ---
def add_north_arrow(ax, lon, lat, length=0.03, width=0.003, head_width=0.015, head_length=0.015, fontsize=18):
    ax.add_patch(FancyArrow(
        lon, lat, 0, length, 
        width=width, head_width=head_width, head_length=head_length, 
        color='black', transform=ccrs.PlateCarree(), zorder=10
    ))
    ax.text(lon, lat + length + 0.025, 'N', ha='center', va='center', fontsize=fontsize, color='black', transform=ccrs.PlateCarree(), zorder=10)


def get_station_code(station_name_str):
    """提取站點代碼"""
    match = re.search(r'(?i)(?:rf_?|rfhourly)?([A-Z0-9]{2,4})', str(station_name_str))
    if match:
        return match.group(1).upper()
    return None

def plot_trend_maps(trend_analysis_path, station_info_path, shapefile_path, output_plot_path):
    os.makedirs(output_plot_path, exist_ok=True)
    print(f"圖表輸出目錄已準備就緒: '{output_plot_path}'")

    # --- 1. 載入地理資訊 ---
    try:
        df_locations = pd.read_csv(station_info_path)
        df_locations.rename(columns=lambda x: x.strip(), inplace=True)
        if 'Station_Code' in df_locations.columns:
             df_locations['Station_Code'] = df_locations['Station_Code'].astype(str).str.upper().str.strip()
        else:
             print("錯誤: 站點總表中找不到 'Station_Code' 欄位。")
             return
    except FileNotFoundError:
        print(f"錯誤: 找不到站點資訊文件: '{station_info_path}'")
        return

    try:
        shp_original_crs = ccrs.epsg(3857) 
        shp_reader = shpreader.Reader(shapefile_path)
        land_geometries = list(shp_reader.geometries())
    except Exception as e_shp:
        print(f"嚴重錯誤: 無法載入 Shapefile: {e_shp}")
        return

    # --- 2. 載入並合併趨勢數據 ---
    print("正在載入趨勢分析數據...")
    trend_files = [f for f in os.listdir(trend_analysis_path) if f.endswith('.csv')]
    indices_to_plot = [f.replace('Trend_Analysis_', '').replace('.csv', '') for f in trend_files]
    
    index_data = {} 
    
    for index_name in indices_to_plot:
        trend_file_path = os.path.join(trend_analysis_path, f"Trend_Analysis_{index_name}.csv")
        try:
            df_trends = pd.read_csv(trend_file_path)
            df_trends['Station_Code'] = df_trends['Station'].apply(get_station_code)
            df_plot = pd.merge(df_trends, df_locations[['Station_Code', 'Latitude', 'Longitude']], on='Station_Code', how='left')
            df_plot.dropna(subset=['Latitude', 'Longitude'], inplace=True)
            if not df_plot.empty:
                index_data[index_name] = df_plot 
        except Exception as e:
            print(f"載入 {index_name} 數據時發生錯誤: {e}")

    valid_indices = [idx for idx in indices_to_plot if idx in index_data and not index_data[idx].empty]
    n_indices = len(valid_indices)
    
    if n_indices == 0:
        print("沒有有效的數據可供繪圖。")
        return

    # --- 3. 開始分批繪製 (雙 GridSpec 上下合併版本) ---
    plots_per_grid = 9  
    rows, cols = 3, 3   
    num_grids = int(np.ceil(n_indices / plots_per_grid))
    
    map_projection = ccrs.PlateCarree()
    extent = [113.8, 114.5, 22.15, 22.6] 

    for grid_i in range(num_grids):
        print(f"\n--- 正在繪製第 {grid_i + 1} 組 (共 {num_grids} 組) ---")
        
        start_idx = grid_i * plots_per_grid
        end_idx = min((grid_i + 1) * plots_per_grid, n_indices)
        current_indices = valid_indices[start_idx:end_idx]
        current_dfs = [index_data[idx] for idx in current_indices]
        num_current_plots = len(current_indices)

        # 計算全局 Colorbar 的最大最小值
        all_slopes = pd.concat([df['MK_Sen_Slope'] for df in current_dfs])
        abs_max = max(abs(all_slopes.min()), abs(all_slopes.max()))
        cmap_slope = 'RdBu_r' 
        norm_slope = mcolors.SymLogNorm(linthresh=0.1, vmin=-abs_max, vmax=abs_max, base=10)

        # ==========================================
        # 建立大畫布
        # ==========================================
        fig_combined = plt.figure(figsize=(20, 32))    
        # 建立兩個獨立的 GridSpec 來精確控制上下半部的邊界與間距
        # 上半部佔據 54% 到 92% 的畫布高度
        gs_top = fig_combined.add_gridspec(rows, cols, wspace=0.12, hspace=0.25, top=0.92, bottom=0.54)
        # 下半部佔據 10% 到 46% 的畫布高度
        gs_bottom = fig_combined.add_gridspec(rows, cols, wspace=0.12, hspace=0.25, top=0.46, bottom=0.10)

        # ------------------------------------------
        # 上半部：繪製 Trend Slope (使用 gs_top)
        # ------------------------------------------
        for i, (index_name, df_plot) in enumerate(zip(current_indices, current_dfs)):
            r, c = i // cols, i % cols
            ax = fig_combined.add_subplot(gs_top[r, c], projection=map_projection)
            
            letter = chr(97 + i) # a, b, c...
            
            ax.scatter(df_plot['Longitude'], df_plot['Latitude'], c=df_plot['MK_Sen_Slope'], 
                       cmap=cmap_slope, norm=norm_slope, s=100, edgecolor='black', linewidth=0.3,
                       transform=map_projection, zorder=5)
            
            ax.set_title(letter, loc='left', fontsize=24, fontweight='bold')
            ax.set_title(f"{index_name}(Slope)", loc='center', fontsize=22, fontweight='bold')
            
            land_feature = cfeature.ShapelyFeature(land_geometries, shp_original_crs, edgecolor='black', facecolor='white', linewidth=0.5)
            ax.set_extent(extent)
            ax.add_feature(land_feature, zorder=2)
            
            gl = ax.gridlines(draw_labels=True, linewidth=0.1, color='gray', alpha=0.3, linestyle='--')
            gl.top_labels = False; gl.right_labels = False
            gl.left_labels = (c == 0); gl.bottom_labels = (r == rows - 1)
            
            add_north_arrow(ax, lon=113.84, lat=22.50)
            add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10)

        # 關閉上半部未使用的空白網格
        for j in range(num_current_plots, plots_per_grid):
            fig_combined.add_subplot(gs_top[j // cols, j % cols]).axis('off')

        # 在上半部與下半部之間的空白地帶 (0.46 ~ 0.54) 置中插入 Colorbar
        cbar_ax = fig_combined.add_axes([0.25, 0.51, 0.5, 0.012]) 
        sm = plt.cm.ScalarMappable(cmap=cmap_slope, norm=norm_slope)
        sm._A = [] 
        cbar = fig_combined.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Slope (units/year)', fontsize=22)
        cbar.ax.tick_params(labelsize=18)

        # ------------------------------------------
        # 下半部：繪製 Trend Significance (使用 gs_bottom)
        # ------------------------------------------
        last_sig_ax = None
        for i, (index_name, df_plot) in enumerate(zip(current_indices, current_dfs)):
            r, c = i // cols, i % cols # gs_bottom 本身就是從 0 開始，所以不需要加 rows
            ax = fig_combined.add_subplot(gs_bottom[r, c], projection=map_projection)
            
            # 連續編號：接續上半部的數量
            letter = chr(97 + num_current_plots + i) 
            
            df_no = df_plot[df_plot['MK_Significant_95%'] == 'No']
            ax.scatter(df_no['Longitude'], df_no['Latitude'], color='lightgrey', s=100, alpha=0.6,
                       edgecolor='k', linewidth=0, label='Not Significant', transform=map_projection, zorder=5)
            
            df_yes = df_plot[df_plot['MK_Significant_95%'] == 'Yes']
            ax.scatter(df_yes['Longitude'], df_yes['Latitude'], color='red', s=100, marker='^', 
                       edgecolor='k', linewidth=0.5, label='Significant (p < 0.05)', transform=map_projection, zorder=6)
            
            ax.set_title(letter, loc='left', fontsize=24, fontweight='bold')
            ax.set_title(f"{index_name}(Significance)", loc='center', fontsize=22, fontweight='bold')
            last_sig_ax = ax

            land_feature = cfeature.ShapelyFeature(land_geometries, shp_original_crs, edgecolor='black', facecolor='white', linewidth=0.5)
            ax.set_extent(extent)
            ax.add_feature(land_feature, zorder=2)
            
            gl = ax.gridlines(draw_labels=True, linewidth=0.1, color='gray', alpha=0.3, linestyle='--')
            gl.top_labels = False; gl.right_labels = False
            gl.left_labels = (c == 0); gl.bottom_labels = (r == rows - 1)
            
            add_north_arrow(ax, lon=113.84, lat=22.50)
            add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10)

        # 關閉下半部未使用的空白網格
        for j in range(num_current_plots, plots_per_grid):
            fig_combined.add_subplot(gs_bottom[j // cols, j % cols]).axis('off')

        # ------------------------------------------
        # 最底部加入圖例
        # ------------------------------------------
        if last_sig_ax:
            handles, labels = last_sig_ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            fig_combined.legend(by_label.values(), by_label.keys(), loc='lower center', 
                                bbox_to_anchor=(0.5, 0.06), ncol=2, frameon=False, 
                                markerscale=2.5, fontsize=24, columnspacing=2.0)

        # 儲存合併後的圖表
        combined_filename = f"Trend_Combined_Grid_Part{grid_i + 1}.jpg"
        fig_combined.savefig(os.path.join(output_plot_path, combined_filename), dpi=300, bbox_inches='tight')
        plt.close(fig_combined)
        print(f"已保存合併圖: {combined_filename}")

    print("所有繪圖完成！")

if __name__ == "__main__":
    trend_analysis_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Trend_Analysis"
    station_info_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
    hksar_shapefile = r"D:\A-Projects\Extreme Precipitation HK Project\HKSAR_boundary\HKSAR.shp"
    output_plots_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Trend_Analysis_Plots"
    
    if os.path.exists(trend_analysis_folder):
        plot_trend_maps(trend_analysis_folder, station_info_file, hksar_shapefile, output_plots_folder)
    else:
        print("路徑錯誤，請檢查 configuration。")