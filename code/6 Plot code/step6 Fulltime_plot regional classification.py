import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import cartopy.feature as cfeature
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrow 
import rioxarray  

# --- 1. 環境變量修復 (針對 Conda 環境常見的 PROJ 報錯) ---
os.environ['PROJ_LIB'] = r'D:\Conda\Library\share\proj'

# --- 比例尺函數 ---
def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=16):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", horizontalalignment='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

# --- 指北針函數 ---
def add_north_arrow(ax, lon, lat, length=0.03):
    ax.add_patch(FancyArrow(lon, lat, 0, length, width=0.003, head_width=0.015, head_length=0.015, color='black', transform=ccrs.PlateCarree(), zorder=10))
    ax.text(lon, lat + length + 0.025, 'N', ha='center', va='center', fontsize=18, color='black', transform=ccrs.PlateCarree(), zorder=10)

# --- 主繪圖函數 ---
def plot_station_clusters_with_terrain(station_info_path, cluster_info_path, shapefile_path, dtm_path, output_plot_path):
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 18

    print("Starting station cluster plotting with the updated DTM data...")

    # A. 數據加載
    try:
        df_locations = pd.read_csv(station_info_path)
        df_clusters = pd.read_csv(cluster_info_path)
        df_plot = pd.merge(df_locations, df_clusters, on='Station_Code', how='inner')
        df_plot.dropna(subset=['Latitude', 'Longitude', 'Cluster'], inplace=True)
        df_plot['Cluster'] = df_plot['Cluster'].astype(int)
    except Exception as e:
        print(f"Error loading CSV data: {e}")
        return

    # B. 定義顏色
    cluster_colors = ['#C6DBEF', '#4292C6', '#08306B']

    # C. 地圖初始化
    fig = plt.figure(figsize=(12, 12))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    extent = [113.8, 114.5, 22.15, 22.6]
    ax.set_extent(extent)

   # D. 地形底圖處理
    try:
        print(f"Reading DTM from: {dtm_path}")
        rds = rioxarray.open_rasterio(dtm_path)
        
        # 強制寫入坐標系
        if rds.rio.crs is None:
            rds.rio.write_crs("EPSG:4326", inplace=True)
            
        # ⚠️ 重要修改：直接提取 TIF 自身的邊界，確保不因手動輸入 extent 而錯位
        left, bottom, right, top = rds.rio.bounds()
        tif_extent = [left, right, bottom, top]
        
        # 繪製 DTM (直接使用文件自帶的 extent)
        ax.imshow(rds.data[0], extent=tif_extent, 
                  cmap='Greys', alpha=1, origin='upper', 
                  vmin=0, vmax=950, 
                  zorder=1, transform=ccrs.PlateCarree())
        
        # 如果你還是想裁切顯示範圍，請在 ax.imshow 之後再設置
        ax.set_extent([113.8, 114.5, 22.15, 22.6], crs=ccrs.PlateCarree())
        
        print("DTM rendering successful using native bounds.")
    except Exception as e:
        print(f"Warning: Terrain layer could not be added. Reason: {e}")

    # E. 行政邊界 (透明填充)
    try:
        gdf_hksar = gpd.read_file(shapefile_path)
        if gdf_hksar.crs is None or gdf_hksar.crs.to_epsg() != 4326:
            gdf_hksar = gdf_hksar.to_crs("EPSG:4326")
        ax.add_geometries(gdf_hksar.geometry, crs=ccrs.PlateCarree(),
                          edgecolor='black', facecolor='none', 
                          linewidth=1.2, zorder=3)
    except Exception as e:
        print(f"Error with shapefile: {e}")

    # F. 站點聚類
    num_clusters = df_plot['Cluster'].max()
    legend_handles = []
    for i in range(1, num_clusters + 1):
        df_sub = df_plot[df_plot['Cluster'] == i]
        if not df_sub.empty:
            color = cluster_colors[i-1]
            ax.scatter(df_sub['Longitude'], df_sub['Latitude'],
                       color=color, s=130, edgecolor='black', linewidth=0.8,
                       transform=ccrs.PlateCarree(), zorder=5)
            legend_handles.append(mpatches.Patch(facecolor=color, edgecolor='black', label=f'Region {i}'))

    # G. 圖件要素
    add_north_arrow(ax, lon=113.84, lat=22.52)
    add_scalebar(ax, lon0=114.35, lat0=22.18, length_km=10)

    # H. 圖例與網格
    ax.legend(handles=legend_handles, title="Clusters", 
              loc='upper center', bbox_to_anchor=(0.5, -0.06), 
              ncol=num_clusters, frameon=False) 

    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.3, linestyle='--')
    gl.top_labels = gl.right_labels = False

    # I. 輸出
    os.makedirs(os.path.dirname(output_plot_path), exist_ok=True)
    plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Successfully generated map: {output_plot_path}")

if __name__ == "__main__":
    # --- 文件路徑更新 ---
    dtm_file = r"D:\A-Projects\Extreme Precipitation HK Project\Terrain_HK\HKSAR DTM\DTM.tif"
    station_info_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
    cluster_info_file = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Regional_Classification\station_clusters.csv"
    hksar_shapefile = r"D:\A-Projects\Extreme Precipitation HK Project\HKSAR_boundary\HKSAR.shp"
    output_path = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Station_Cluster_Terrain_Map.jpg"
    
    # 執行函數
    plot_station_clusters_with_terrain(station_info_file, cluster_info_file, hksar_shapefile, dtm_file, output_path)