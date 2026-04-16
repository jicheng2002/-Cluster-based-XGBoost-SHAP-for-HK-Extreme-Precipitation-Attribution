import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import geopandas as gpd  # 完全使用你成功的 geopandas 方案
import cartopy.feature as cfeature
import rioxarray  
from matplotlib.patches import FancyArrow 

# ==========================================
# --- 0. 全局配置 (Visualization Settings) ---
# ==========================================
os.environ['PROJ_LIB'] = r'D:\Conda\Library\share\proj'

sns.set_style("whitegrid")
sns.set_context("talk") 
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 16, "axes.labelsize": 18, "axes.titlesize": 20,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 18,
    "axes.unicode_minus": False, "axes.linewidth": 1.5
})

BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
INDICES_DIR = os.path.join(BASE_DIR, "Precipitation", "Pre_Index")
STATION_INFO = os.path.join(BASE_DIR, "Precipitation", "station_table_a_full.csv")
SHP_PATH = os.path.join(BASE_DIR, "HKSAR_boundary", "HKSAR.shp")
DTM_PATH = os.path.join(BASE_DIR, "Terrain_HK", "HKSAR DTM", "DTM.tif") 
CSV_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "Period_Comparison")

OUTPUT_MAP_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Regional_Classification")
OUTPUT_BOX_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Boxplots_Comparison")
for d in [OUTPUT_MAP_DIR, OUTPUT_BOX_DIR]: os.makedirs(d, exist_ok=True)

COLOR_PALETTE = ['#C6DBEF', '#4292C6', '#08306B']
INDICES = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
PERIODS = [("Period1", 1985, 2004), ("Period2", 2005, 2025)]

# ==========================================
# --- 1. 地圖輔助函數 ---
# ==========================================
def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=16):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", horizontalalignment='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

def add_north_arrow(ax, lon, lat, length=0.03, width=0.003, head_width=0.015, head_length=0.015, fontsize=18):
    ax.add_patch(FancyArrow(lon, lat, 0, length, width=width, head_width=head_width, head_length=head_length, color='black', transform=ccrs.PlateCarree(), zorder=10))
    ax.text(lon, lat + length + 0.025, 'N', ha='center', va='center', fontsize=fontsize, color='black', transform=ccrs.PlateCarree(), zorder=10)

def get_station_code(filename):
    match = re.search(r'rf_([A-Z0-9]+)_hourly\.csv', filename, re.IGNORECASE)
    if match: return match.group(1).upper()
    match_backup = re.search(r'(?:rf_?|rfhourly)?([A-Z0-9]{2,4})\.csv', filename, re.IGNORECASE)
    if match_backup: return match_backup.group(1).upper()
    return None

def setup_map_ax(ax):
    """【完全複製你成功代碼的邏輯】"""
    
    # 1. 繪製 DTM 地形
    try:
        if os.path.exists(DTM_PATH):
            rds = rioxarray.open_rasterio(DTM_PATH)
            if rds.rio.crs is None:
                rds.rio.write_crs("EPSG:4326", inplace=True)
            left, bottom, right, top = rds.rio.bounds()
            tif_extent = [left, right, bottom, top]
            ax.imshow(rds.data[0], extent=tif_extent, 
                      cmap='Greys', alpha=1, origin='upper', 
                      vmin=0, vmax=950, 
                      zorder=1, transform=ccrs.PlateCarree())
    except Exception as e:
        print(f"Warning: Terrain layer could not be added. Reason: {e}")

    # 2. 設置範圍 (在 imshow 之後設置)
    ax.set_extent([113.8, 114.5, 22.15, 22.6], crs=ccrs.PlateCarree())

    # 3. 繪製行政邊界 (使用 geopandas)
    try:
        if os.path.exists(SHP_PATH):
            gdf_hksar = gpd.read_file(SHP_PATH)
            if gdf_hksar.crs is None or gdf_hksar.crs.to_epsg() != 4326:
                gdf_hksar = gdf_hksar.to_crs("EPSG:4326")
            ax.add_geometries(gdf_hksar.geometry, crs=ccrs.PlateCarree(),
                              edgecolor='black', facecolor='none', 
                              linewidth=1.2, zorder=4)
        else:
            ax.coastlines(color='black', linewidth=1.2, zorder=4)
    except Exception as e:
        print(f"Error with shapefile: {e}")

    # 4. 繪製網格
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='black', alpha=0.3, linestyle='--', zorder=2)
    gl.top_labels = False; gl.right_labels = False
    gl.xlines = False; gl.ylines = False
    gl.xlabel_style = {'size': 16, 'family': 'Times New Roman', 'color': 'black'}
    gl.ylabel_style = {'size': 16, 'family': 'Times New Roman', 'color': 'black'}
    
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5) 
        
    return gl

# ==========================================
# --- 2. 核心繪圖功能 ---
# ==========================================
def plot_three_combined_maps(df_p1, df_p2):
    print("\n-> Plotting 3-in-1 Combined Map (Upper: P1 & P2, Lower: Change) with Terrain...")
    if not os.path.exists(STATION_INFO): 
        print("[Error] Station Info not found."); return
    df_loc = pd.read_csv(STATION_INFO)
    
    fig = plt.figure(figsize=(24, 15))
    gs = fig.add_gridspec(2, 4, hspace=0.15, wspace=0.1)
    
    ax1 = fig.add_subplot(gs[0, 0:2], projection=ccrs.PlateCarree())
    ax2 = fig.add_subplot(gs[0, 2:4], projection=ccrs.PlateCarree())
    ax3 = fig.add_subplot(gs[1, 1:3], projection=ccrs.PlateCarree()) 

    legend_handles_top, legend_labels_top = [], []
    
    # ---------------------------------------------------------
    # 1. 繪製上半部
    # ---------------------------------------------------------
    periods_info = [("P1 (1985-2004)", df_p1, ax1, 'a'), ("P2 (2005-2025)", df_p2, ax2, 'b')]
    
    for i, (p_name, df_res, ax, letter) in enumerate(periods_info):
        if df_res.empty: continue
        df_map = pd.merge(df_res, df_loc, on='Station_Code', how='left').dropna(subset=['Latitude', 'Longitude'])
        
        gl = setup_map_ax(ax)
        gl.left_labels = (i == 0)

        for k in range(1, 4):
            df_k = df_map[df_map['Cluster'] == k]
            if not df_k.empty:
                scatter = ax.scatter(df_k['Longitude'], df_k['Latitude'], c=[COLOR_PALETTE[k-1]], 
                                     s=250, edgecolor='black', linewidth=1.2, transform=ccrs.PlateCarree(), zorder=5)
                if i == 0:
                    legend_handles_top.append(scatter)
                    legend_labels_top.append(f'Cluster {k} {"(Low)" if k==1 else "(Mid)" if k==2 else "(High)"}')

        ax.set_title(letter, loc='left', fontsize=26, fontweight='bold')
        ax.set_title(p_name, loc='center', fontsize=26, fontweight='bold', pad=15)
        add_north_arrow(ax, lon=113.84, lat=22.50)
        add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10)

    # ---------------------------------------------------------
    # 2. 繪製下半部
    # ---------------------------------------------------------
    df_merged = pd.merge(df_p1, df_p2, on='Station_Code', suffixes=('_p1', '_p2'))
    df_merged['Change'] = df_merged['Cluster_p2'] - df_merged['Cluster_p1']
    df_map_change = pd.merge(df_merged, df_loc, on='Station_Code', how='left').dropna(subset=['Latitude', 'Longitude'])

    gl3 = setup_map_ax(ax3)
    gl3.left_labels = True

    df_up = df_map_change[df_map_change['Change'] > 0]
    df_down = df_map_change[df_map_change['Change'] < 0]
    df_same = df_map_change[df_map_change['Change'] == 0]

    legend_handles_bot, legend_labels_bot = [], []

    if not df_same.empty:
        s_same = ax3.scatter(df_same['Longitude'], df_same['Latitude'], c='lightgray', marker='o', 
                             s=150, edgecolor='black', linewidth=1, transform=ccrs.PlateCarree(), zorder=5)
        legend_handles_bot.append(s_same); legend_labels_bot.append('No Change')
        
    if not df_up.empty:
        s_up = ax3.scatter(df_up['Longitude'], df_up['Latitude'], c='#D62728', marker='^', 
                           s=350, edgecolor='black', linewidth=1.2, transform=ccrs.PlateCarree(), zorder=5)
        legend_handles_bot.append(s_up); legend_labels_bot.append('Upgraded (Intensity ↑)')
        
    if not df_down.empty:
        s_down = ax3.scatter(df_down['Longitude'], df_down['Latitude'], c='black', marker='v', 
                             s=350, edgecolor='white', linewidth=1.2, transform=ccrs.PlateCarree(), zorder=5)
        legend_handles_bot.append(s_down); legend_labels_bot.append('Downgraded (Intensity ↓)')

    ax3.set_title('c', loc='left', fontsize=26, fontweight='bold')
    ax3.set_title("Station Cluster Changes (1985-2004 vs 2005-2025)", loc='center', fontsize=26, fontweight='bold', pad=15)
    add_north_arrow(ax3, lon=113.84, lat=22.50)
    add_scalebar(ax3, lon0=114.36, lat0=22.18, length_km=10)

    # ---------------------------------------------------------
    # 3. 圖例設置
    # ---------------------------------------------------------
    if legend_handles_top:
        ax_leg_left = fig.add_subplot(gs[1, 0])
        ax_leg_left.axis('off') 
        ax_leg_left.legend(legend_handles_top, legend_labels_top, loc='center', 
                           ncol=1, frameon=False, prop={'size': 20, 'weight': 'bold'})
        
    if legend_handles_bot:
        ax_leg_right = fig.add_subplot(gs[1, 3])
        ax_leg_right.axis('off') 
        ax_leg_right.legend(legend_handles_bot, legend_labels_bot, loc='center', 
                             ncol=1, frameon=False, prop={'size': 20, 'weight': 'bold'})
    
    plt.subplots_adjust(bottom=0.05, top=0.95) 
    
    out_path = os.path.join(OUTPUT_MAP_DIR, "Map_Combined_P1_P2_and_Change.jpg")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"      [Saved 3-in-1 Map]: {out_path}")

# ==========================================
# --- 3. 箱線圖繪製功能 (獨立) ---
# ==========================================
def plot_validation_boxplots(df_cluster, period_name, start, end):
    print(f"-> Generating Boxplots for {period_name}...")
    valid_stations = set(df_cluster['Station_Code'])
    plot_data = []
    for idx_name in INDICES:
        folder = os.path.join(INDICES_DIR, idx_name)
        if not os.path.exists(folder): continue
        for f in os.listdir(folder):
            code = get_station_code(f)
            if code in valid_stations:
                try:
                    df = pd.read_csv(os.path.join(folder, f))
                    df = df[(df['Year'] >= start) & (df['Year'] <= end)]
                    for val in df[idx_name].values:
                        plot_data.append({'Station_Code': code, 'Index_Name': idx_name, 'Value': val})
                except: pass
    if not plot_data: return

    df_final = pd.merge(pd.DataFrame(plot_data), df_cluster, on='Station_Code', how='inner')
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    fig.suptitle(f'Precipitation Indices by Cluster - {period_name} ({start}-{end})', fontsize=26, fontweight='bold', y=0.98) 
    axes = axes.flatten()
    
    for i, idx_name in enumerate(INDICES):
        ax = axes[i]
        subset = df_final[df_final['Index_Name'] == idx_name]
        if subset.empty: ax.set_visible(False); continue

        counts = subset['Cluster'].value_counts().sort_index()
        sns.boxplot(data=subset, x='Cluster', y='Value', palette={1:COLOR_PALETTE[0], 2:COLOR_PALETTE[1], 3:COLOR_PALETTE[2]}, width=0.6, ax=ax, flierprops={"marker": "d", "markersize": 4, "markerfacecolor": "gray", "markeredgecolor": "none"})
        
        ax.set_title(chr(97 + i), loc='left', fontsize=20, fontweight='bold')
        ax.set_title(idx_name, loc='center', fontsize=20, fontweight='bold', pad=10)
        ax.set_ylabel(f"{idx_name} Value", fontsize=16, fontweight='bold')
        ax.set_xlabel("") 
        
        new_labels = [f"Reg {c}\n({'Low' if c==1 else 'Mid' if c==2 else 'High'})\n$n={counts.get(c, 0)}$" for c in sorted(subset['Cluster'].unique())]
        ax.set_xticks(range(len(new_labels)))
        ax.set_xticklabels(new_labels)
        ax.tick_params(axis='both', which='major', labelsize=14)
        for spine in ax.spines.values(): spine.set_edgecolor('black'); spine.set_linewidth(1.2)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.grid(axis='x', visible=False)

    plt.tight_layout(rect=[0, 0, 1, 0.96]) 
    out_path = os.path.join(OUTPUT_BOX_DIR, f"Boxplots_{period_name}.jpg")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(); print(f"      [Saved Boxplot]: {out_path}")

# ==========================================
# --- 4. 主程序執行區 ---
# ==========================================
if __name__ == "__main__":
    cluster_results = {}
    
    for p_name, s, e in PERIODS:
        csv_path = os.path.join(CSV_DIR, f"Cluster_{p_name}_{s}_{e}.csv")
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            cluster_results[p_name] = df
            plot_validation_boxplots(df, p_name, s, e)
        else:
            print(f"[Error] 找不到文件: {csv_path}")
            
    if "Period1" in cluster_results and "Period2" in cluster_results:
        df1, df2 = cluster_results["Period1"], cluster_results["Period2"]
        plot_three_combined_maps(df1, df2)
        
    print("\n✅ Visualization Finished.")