import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd  
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
from scipy.stats import mstats
from matplotlib.patches import FancyArrow 

# --- 0. 全局設置與環境變量修復 ---
# 保留你原本的 PROJ 庫路徑
os.environ['PROJ_LIB'] = r'D:\Conda\Library\share\proj'

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 18,
    "axes.unicode_minus": False
})

# --- 1. 路徑設定 (保持不變) ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
LANDSCAPE_FILE = os.path.join(BASE_DIR, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
STATION_INFO_FILE = os.path.join(BASE_DIR, "Precipitation", "station_table_a_full.csv")
SHAPEFILE_PATH = os.path.join(BASE_DIR, "HKSAR_boundary", "HKSAR.shp")
CSV_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "Period_Comparison") 
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Urban_Trend_Maps")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PERIODS = {"Period 1 (1985-2004)": (1985, 2004), "Period 2 (2005-2025)": (2005, 2025)}
METRICS = {'UR': 'Urban Ratio', 'PD': 'Patch Density'}

# --- 2. 地圖輔助函數 ---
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

# --- 3. 數據處理函數 ---
def calculate_sens_slope(series):
    data = series.dropna()
    if len(data) < 5: return 0
    slope, intercept, lo, hi = mstats.theilslopes(data)
    return slope

def prepare_trend_data():
    print("正在讀取並計算趨勢數據 (含站點篩選)...")
    df_urban = pd.read_csv(LANDSCAPE_FILE)
    df_urban.columns = df_urban.columns.str.strip()
    
    df_loc = pd.read_csv(STATION_INFO_FILE)
    df_loc['Station_Code'] = df_loc['Station_Code'].astype(str).str.upper().str.strip()
    
    plot_data = {}
    for p_name, (start, end) in PERIODS.items():
        mask = (df_urban['Year'] >= start) & (df_urban['Year'] <= end) & (df_urban['Buffer_km'] == 3)
        df_p = df_urban[mask].copy()
        
        trends = df_p.groupby('Station_Code').apply(lambda x: pd.Series({
            'UR_slope': calculate_sens_slope(x['UR']),
            'PD_slope': calculate_sens_slope(x['PD'])
        })).reset_index()
        
        df_merged = pd.merge(trends, df_loc[['Station_Code', 'Latitude', 'Longitude']], on='Station_Code')
        
        period_prefix = "Period1" if start == 1985 else "Period2"
        cluster_file = os.path.join(CSV_DIR, f"Cluster_{period_prefix}_{start}_{end}.csv")
        
        if os.path.exists(cluster_file):
            df_cluster = pd.read_csv(cluster_file)
            valid_stations = df_cluster['Station_Code'].astype(str).str.upper().str.strip().unique()
            df_merged = df_merged[df_merged['Station_Code'].isin(valid_stations)]
            
        plot_data[p_name] = df_merged
        
    return plot_data

# --- 4. 繪圖主程序 ---
def plot_urban_trend_comparison():
    data_dict = prepare_trend_data()
    
    # 稍微調整圖表尺寸以適應座標文字
    fig, axes = plt.subplots(2, 2, figsize=(24, 16), 
                             subplot_kw={'projection': ccrs.PlateCarree()},
                             constrained_layout=False)  
    extent = [113.8, 114.55, 22.15, 22.6]
    
    try:
        gdf_hksar = gpd.read_file(SHAPEFILE_PATH)
        if gdf_hksar.crs is None or gdf_hksar.crs.to_epsg() != 4326:
            gdf_hksar = gdf_hksar.to_crs("EPSG:4326")
        hksar_geoms = gdf_hksar.geometry
    except Exception as e:
        print(f"Error loading shapefile: {e}")
        hksar_geoms = []

    all_df = pd.concat(data_dict.values())
    letters = [['a', 'b'], ['c', 'd']]
    
    for row_idx, (m_key, m_name) in enumerate(METRICS.items()):
        col_name = f'{m_key}_slope'
        
        vabs_max = max(abs(all_df[col_name].min()), abs(all_df[col_name].max()))
        if vabs_max == 0: vabs_max = 0.01
        norm = mcolors.TwoSlopeNorm(vmin=-vabs_max, vcenter=0, vmax=vabs_max)
        
        last_sc = None
        for col_idx, (p_name, df_plot) in enumerate(data_dict.items()):
            ax = axes[row_idx, col_idx]
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            
            # --- 添加經緯度網格與標籤 ---
            gl = ax.gridlines(draw_labels=True, dms=False, x_inline=False, y_inline=False,
                              linewidth=0, color='gray', alpha=0.5, linestyle='--')
            gl.top_labels = False    # 隱藏頂部標籤
            gl.right_labels = False  # 隱藏右側標籤
            gl.xlabel_style = {'size': 22}
            gl.ylabel_style = {'size': 22}

            # 只在最左側子圖顯示緯度標籤
            if col_idx != 0:
                gl.left_labels = False
            
            # 只在最下方子圖顯示經度標籤
            if row_idx != 1:
                gl.bottom_labels = False
            
            # --- 添加邊界與數據 ---
            if len(hksar_geoms) > 0:
                ax.add_geometries(hksar_geoms, crs=ccrs.PlateCarree(),
                                  edgecolor='black', facecolor='none', 
                                  linewidth=1, zorder=1)
            else:
                ax.coastlines(color='black', linewidth=1, zorder=1)
            
            sc = ax.scatter(df_plot['Longitude'], df_plot['Latitude'], 
                            c=df_plot[col_name], s=250, 
                            cmap='RdBu_r', norm=norm, 
                            edgecolor='black', linewidth=1.2, zorder=5, transform=ccrs.PlateCarree())
            last_sc = sc

            # --- 標題與序號排版 ---
            # 左上角序號 (a, b, c, d)
            ax.set_title(letters[row_idx][col_idx], loc='left', fontsize=28, fontweight='bold')
            
            # 第一排顯示時期標題 (增加 pad 以防重疊)
            if row_idx == 0:
                ax.set_title(p_name, loc='center', fontsize=28, fontweight='bold', pad=25)
            
            # 最左側顯示指標名稱 (UR / PD)，x 座標調整為 -0.25 以免重疊座標文字
            if col_idx == 0:
                ax.text(-0.15, 0.5, m_key, va='center', ha='center', rotation='vertical', 
                        transform=ax.transAxes, fontsize=32, fontweight='bold')
                add_north_arrow(ax, lon=113.85, lat=22.50)
                
            # 右側圖加入比例尺
            if col_idx == 1:
                add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10)

            # 強化邊框
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.5)

        # --- Colorbar 設置 ---
        cax = fig.add_axes([0.92, 0.53 - row_idx*0.42, 0.015, 0.35]) 
        cb = plt.colorbar(last_sc, cax=cax)
        cb.set_label('Trend (units/yr)', fontsize=18)
        cb.ax.tick_params(labelsize=16)

    # 調整子圖間距以容納座標
    plt.subplots_adjust(left=0.12, right=0.9, top=0.88, bottom=0.1, wspace=0.1, hspace=0.1)
    
    # 保持原有的圖名
    save_path = os.path.join(OUTPUT_DIR, "Urban_Trend_Spatial_Formatted.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 成功保存格式化趨勢地圖至: {save_path}")
    plt.close()

if __name__ == "__main__":
    plot_urban_trend_comparison()