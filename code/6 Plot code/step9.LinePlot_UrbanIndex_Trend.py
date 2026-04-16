import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
from scipy.stats import linregress
from matplotlib.patches import FancyArrow
from matplotlib.gridspec import GridSpec

# ==========================================
# --- 0. 全局配置 (Visualization Settings) ---
# ==========================================
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "font.size": 16, "axes.labelsize": 20, "axes.titlesize": 22,
    "xtick.labelsize": 16, "ytick.labelsize": 16,
    "axes.unicode_minus": False, "axes.linewidth": 1.5
})

BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
LANDSCAPE_FILE = os.path.join(BASE_DIR, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
STATION_INFO = os.path.join(BASE_DIR, "Precipitation", "station_table_a_full.csv")
SHP_PATH = os.path.join(BASE_DIR, "HKSAR_boundary", "HKSAR.shp")

OUTPUT_MAP_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Urban_Trend_Maps")
os.makedirs(OUTPUT_MAP_DIR, exist_ok=True)

# 參數設定
PERIODS = [
    ("Period 1 (1985-2004)", 1985, 2004),
    ("Period 2 (2005-2025)", 2005, 2025)
]
METRICS = ['UR', 'PD']
BUFFER_KM = 3

# ==========================================
# --- 1. 輔助函數 ---
# ==========================================
def add_scalebar(ax, lon0, lat0, length_km, linewidth=2, fontsize=14):
    lon_len = length_km / (111.32 * np.cos(np.radians(lat0)))
    ax.hlines(y=lat0, xmin=lon0, xmax=lon0 + lon_len, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    tick_h = 0.004 
    ax.vlines(x=lon0, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.vlines(x=lon0 + lon_len, ymin=lat0 - tick_h, ymax=lat0 + tick_h, colors="black", ls="-", lw=linewidth, transform=ccrs.PlateCarree(), zorder=10)
    ax.text(lon0 + lon_len / 2, lat0 + 0.008, f"{length_km} km", ha='center', fontsize=fontsize, transform=ccrs.PlateCarree(), zorder=10)

def add_north_arrow(ax, lon, lat, length=0.03, width=0.003, head_width=0.015, head_length=0.015, fontsize=16):
    ax.add_patch(FancyArrow(lon, lat, 0, length, width=width, head_width=head_width, head_length=head_length, color='black', transform=ccrs.PlateCarree(), zorder=10))
    ax.text(lon, lat + length + 0.02, 'N', ha='center', va='center', fontsize=fontsize, color='black', transform=ccrs.PlateCarree(), zorder=10)

def standardize_col(df):
    df.columns = df.columns.str.strip()
    if 'Station_Code' not in df.columns:
        for name in ['Station_Co', 'Station', 'ID', 'Station_ID', 'Code']:
            match = next((c for c in df.columns if c.lower() == name.lower()), None)
            if match:
                df.rename(columns={match: 'Station_Code'}, inplace=True)
                break
    df['Station_Code'] = df['Station_Code'].astype(str).str.upper().str.strip()
    return df

def calculate_trend_slope(series_y, series_x):
    """計算線性回歸斜率 (趨勢)"""
    if len(series_y) < 5: return np.nan
    slope, _, _, _, _ = linregress(series_x, series_y)
    return slope

# ==========================================
# --- 2. 數據處理 ---
# ==========================================
def prepare_trend_data():
    print("-> Loading and processing data...")
    if not os.path.exists(LANDSCAPE_FILE) or not os.path.exists(STATION_INFO):
        print("[Error] Data files not found."); return None

    df_land = standardize_col(pd.read_csv(LANDSCAPE_FILE))
    df_loc = standardize_col(pd.read_csv(STATION_INFO))[['Station_Code', 'Latitude', 'Longitude']]
    
    if 'Buffer_km' in df_land.columns:
        df_land = df_land[df_land['Buffer_km'] == BUFFER_KM]
    df_land['Year'] = pd.to_numeric(df_land['Year'], errors='coerce')
    
    records = []
    stations = df_land['Station_Code'].unique()
    
    for stn in stations:
        stn_data = df_land[df_land['Station_Code'] == stn]
        row_data = {'Station_Code': stn}
        
        for metric in METRICS:
            if metric not in stn_data.columns: continue
            for p_name, s_year, e_year in PERIODS:
                period_df = stn_data[(stn_data['Year'] >= s_year) & (stn_data['Year'] <= e_year)].dropna(subset=[metric])
                slope = calculate_trend_slope(period_df[metric], period_df['Year'])
                # 保存特徵列，例如 "UR_Period 1 (1985-2004)"
                row_data[f"{metric}_{p_name}"] = slope
                
        records.append(row_data)

    df_trend = pd.DataFrame(records)
    df_final = pd.merge(df_loc, df_trend, on='Station_Code', how='inner').dropna(subset=['Latitude', 'Longitude'])
    return df_final

# ==========================================
# --- 3. 繪製地圖 ---
# ==========================================
def plot_urban_trends(df):
    if df is None or df.empty: return
    print("-> Plotting Urban Form Trends Map...")

    fig = plt.figure(figsize=(22, 14))
    # GridSpec: 2 行, 3 列 (最後一列留給 Colorbar)
    gs = GridSpec(2, 3, width_ratios=[1, 1, 0.03], wspace=0.05, hspace=0.15)
    
    letters = ['a', 'b', 'c', 'd']
    cmap = 'RdBu_r' # 紅白藍漸變 (紅增藍減)

    for row_idx, metric in enumerate(METRICS):
        
        # 1. 獲取該指標在兩個時期的最大絕對斜率，用以統一整行的 Colorbar 範圍
        col_names = [f"{metric}_{p_name}" for p_name, _, _ in PERIODS]
        valid_slopes = df[col_names].values.flatten()
        valid_slopes = valid_slopes[~np.isnan(valid_slopes)]
        
        if len(valid_slopes) == 0: continue
        vmax = np.max(np.abs(valid_slopes))
        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)

        for col_idx, (p_name, _, _) in enumerate(PERIODS):
            col_data = f"{metric}_{p_name}"
            
            ax = fig.add_subplot(gs[row_idx, col_idx], projection=ccrs.PlateCarree())
            ax.set_extent([113.8, 114.5, 22.15, 22.6])
            
            # 加載底圖
            if os.path.exists(SHP_PATH):
                shp_reader = shpreader.Reader(SHP_PATH)
                land_feat = cfeature.ShapelyFeature(list(shp_reader.geometries()), ccrs.epsg(3857), edgecolor='black', facecolor='white', linewidth=1)
                ax.add_feature(land_feat, zorder=2)
            else:
                ax.coastlines()
            
            # 移除網格線，復刻你的參考圖風格
            # 只保留基本外框
            for spine in ax.spines.values(): spine.set_edgecolor('black')

            # 繪製散點 (加上粗黑邊 edgecolor='black')
            df_plot = df.dropna(subset=[col_data])
            sc = ax.scatter(
                df_plot['Longitude'], df_plot['Latitude'], 
                c=df_plot[col_data], cmap=cmap, norm=norm,
                s=200, edgecolor='black', linewidth=1.5, 
                transform=ccrs.PlateCarree(), zorder=5
            )

            # 標註 a, b, c, d
            letter = letters[row_idx * 2 + col_idx]
            ax.set_title(letter, loc='left', fontsize=22, fontweight='bold', pad=10)

            # 頂部列標籤 (僅第一行顯示 Period 1 / Period 2)
            if row_idx == 0:
                ax.set_title(p_name, loc='center', fontsize=24, fontweight='bold', pad=15)

            # 左側行標籤 (僅第一列顯示 UR / PD)
            if col_idx == 0:
                ax.text(-0.08, 0.5, metric, va='center', ha='center', rotation='vertical', 
                        transform=ax.transAxes, fontsize=26, fontweight='bold')
                add_north_arrow(ax, lon=113.84, lat=22.51) # 只在左側圖加指北針

            # 右下角比例尺 (只在右側圖加)
            if col_idx == 1:
                add_scalebar(ax, lon0=114.36, lat0=22.18, length_km=10)

        # 每一行的末尾添加獨立的 Colorbar
        cbar_ax = fig.add_subplot(gs[row_idx, 2])
        cbar = fig.colorbar(sc, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=16)
        
        # 設置 Colorbar 標籤
        cbar_label = 'Trend (units/yr)' if metric == 'UR' else 'Trend (units/yr)'
        cbar.set_label(cbar_label, fontsize=16)

    # 總標題
    fig.suptitle("Urban Form Trends Comparison", fontsize=30, fontweight='bold', y=1.02)
    
    plt.subplots_adjust(bottom=0.05, top=0.92)
    
    out_path = os.path.join(OUTPUT_MAP_DIR, "Urban_Trends_P1_vs_P2_Recreated.jpg")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Success! Map saved to: {out_path}")

# ==========================================
# --- 主程序 ---
# ==========================================
if __name__ == "__main__":
    df_trends = prepare_trend_data()
    plot_urban_trends(df_trends)