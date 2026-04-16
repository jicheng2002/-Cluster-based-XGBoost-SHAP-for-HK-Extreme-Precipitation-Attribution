import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import cartopy.crs as ccrs
import geopandas as gpd
from matplotlib.patches import FancyArrow
import libpysal
from esda.getisord import G_Local
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 0. 全局設置與地圖裝飾函數
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 18

def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=16):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", horizontalalignment='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

def add_north_arrow(ax, lon, lat, length=0.03, width=0.003, head_width=0.015, head_length=0.015, fontsize=18):
    ax.add_patch(FancyArrow(
        lon, lat, 0, length, 
        width=width, head_width=head_width, head_length=head_length, 
        color='black', transform=ccrs.PlateCarree(), zorder=10
    ))
    ax.text(lon, lat + length + 0.025, 'N', ha='center', va='center', fontsize=fontsize, color='black', transform=ccrs.PlateCarree(), zorder=10)

# ==========================================
# 1. 空間自相關算法核心
# ==========================================
def calculate_hotspots(gdf, weight_matrix, column_name):
    gi_star = G_Local(gdf[column_name].values, weight_matrix, star=True)
    z_scores = gi_star.Zs
    p_values = gi_star.p_sim 
    
    categories = np.zeros(len(gdf), dtype=int)
    for i in range(len(gdf)):
        z, p = z_scores[i], p_values[i]
        if p <= 0.01 and z > 0: categories[i] = 3
        elif p <= 0.05 and z > 0: categories[i] = 2
        elif p <= 0.10 and z > 0: categories[i] = 1
        elif p <= 0.01 and z < 0: categories[i] = -3
        elif p <= 0.05 and z < 0: categories[i] = -2
        elif p <= 0.10 and z < 0: categories[i] = -1
        else: categories[i] = 0
    return categories

# ==========================================
# 2. 主繪圖流程
# ==========================================
def plot_all_indices_hotspot(data_path, shapefile_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    print("Starting 3x3 Hotspot Map plotting...")
    
    # --- A. 載入 Shapefile ---
    try:
        gdf_hksar = gpd.read_file(shapefile_path)
        if gdf_hksar.crs.to_epsg() != 4326:
            gdf_hksar = gdf_hksar.to_crs("EPSG:4326")
        hksar_geometries = gdf_hksar.geometry
    except Exception as e:
        print(f"Error loading shapefile: {e}")
        return

    # --- B. 載入屬性數據 ---
    print("正在準備數據並計算空間權重...")
    # [注意] 實際使用時請替換為您讀取 CSV 的邏輯
    np.random.seed(42)
    num_stations = 40
    indices = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
    
    mock_data = {
        'Station_Code': [f'STN_{i}' for i in range(num_stations)],
        'Longitude': np.random.uniform(113.85, 114.35, num_stations),
        'Latitude': np.random.uniform(22.18, 22.55, num_stations)
    }
    for idx in indices:
        mock_data[idx] = np.random.normal(100, 20, num_stations)
        
    df = pd.DataFrame(mock_data)
    
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.Longitude, df.Latitude), crs="EPSG:4326")
    w = libpysal.weights.KNN.from_dataframe(gdf, k=5)
    w.transform = 'R'

    for idx in indices:
        gdf[f"{idx}_Hotspot"] = calculate_hotspots(gdf, w, idx)

    # --- C. 繪圖佈局 (3x3 九宮格) ---
    print("正在繪製九宮格熱點地圖...")
    map_projection = ccrs.PlateCarree()
    extent = [113.8, 114.45, 22.15, 22.6]
    
    fig, axes = plt.subplots(3, 3, figsize=(26, 22), subplot_kw={'projection': map_projection})

    colors = ['#4575b4', '#91bfdb', '#e0f3f8', '#ffffbf', '#fee090', '#fc8d59', '#d73027']
    cmap = ListedColormap(colors)

    for i, idx in enumerate(indices):
        r, c = i // 3, i % 3
        ax = axes[r, c]
        col_name = f"{idx}_Hotspot"
        
        ax.set_extent(extent)
        
      #   # [關鍵修改 1] 去除子圖邊框
      #   ax.spines['geo'].set_visible(False)
        
        ax.add_geometries(hksar_geometries, crs=ccrs.PlateCarree(),
                          edgecolor='black', facecolor='#f8f8f8', # 底色稍微調淺，提升質感
                          linewidth=0.8, zorder=1)
        
        ax.scatter(gdf['Longitude'], gdf['Latitude'], c=gdf[col_name], 
                   cmap=cmap, vmin=-3.5, vmax=3.5, s=200, edgecolor='black', linewidth=0.8, 
                   transform=ccrs.PlateCarree(), zorder=5)
        
        # [關鍵修改 3] 優化經緯度網格
# 原本的代碼
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True, 
                  linewidth=0.5, color='gray', alpha=0.3, linestyle='--')
        gl.top_labels = False; gl.right_labels = False
        # 修改後的代碼：所有子圖都顯示左側和下方的經緯度
        gl.left_labels = True
        gl.bottom_labels = True
        gl.xlabel_style = {'size': 14}; gl.ylabel_style = {'size': 14}
        gl.xlines = False  
        gl.ylines = False
        
        # [關鍵修改 2] 標號去除括號
        ax.set_title(f"{chr(97+i)}  {idx}", loc='left', fontsize=24, fontweight='bold', pad=12)

        # 指北針與比例尺保持不變
        # 修改後的代碼：每個子圖都加指北針，但比例尺依然只留在最後一張保持版面乾淨
        add_north_arrow(ax, lon=113.84, lat=22.50)
        if i == 8: add_scalebar(ax, lon0=114.28, lat0=22.18, length_km=10)

    # --- D. 添加全局圖例 ---
    legend_labels = {
        3: 'Hot Spot (99%)', 2: 'Hot Spot (95%)', 1: 'Hot Spot (90%)', 0: 'Not Significant',
        -1: 'Cold Spot (90%)', -2: 'Cold Spot (95%)', -3: 'Cold Spot (99%)'
    }
    patches = [mpatches.Patch(color=colors[k], label=legend_labels[val], ec='black', lw=0.5) 
               for k, val in enumerate([-3, -2, -1, 0, 1, 2, 3])]
    
    fig.legend(handles=patches, loc='lower center', ncol=7, fontsize=20, bbox_to_anchor=(0.5, 0.06), frameon=False)

    plt.subplots_adjust(bottom=0.12, hspace=0.15, wspace=0.1)
    
    out_file = os.path.join(output_dir, "Overall_40yr_Hotspot_Matrix.jpg")
    try:
        fig.savefig(out_file, dpi=300, bbox_inches='tight')
        print(f"繪圖完成！已保存至: {out_file}")
    except Exception as e:
        print(f"Error saving plot: {e}")
    finally:
        plt.close(fig)

if __name__ == "__main__":
    base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
    data_csv = os.path.join(base_dir, "Analysis_Result", "All_Indices_40yr_Average.csv") 
    shapefile = os.path.join(base_dir, "HKSAR_boundary", "HKSAR.shp")
    out_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "Hotspot_Plots")
    
    plot_all_indices_hotspot(data_csv, shapefile, out_dir)