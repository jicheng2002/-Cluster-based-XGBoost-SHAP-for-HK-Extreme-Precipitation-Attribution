import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os

def plot_split_trend_map(nc_path, output_dir):
    """
    繪製 1x2 上下排列的趨勢對比圖：
    1. 前20年 (1985-2004)
    2. 後20年 (2005-2024)
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"1. 正在讀取數據: {nc_path}")
    ds = xr.open_dataset(nc_path)

    # --- 步驟 1: 數據預處理 (月 -> 年) ---
    print("2. 正在計算年平均...")
    # 計算年均溫 (使用 '1YE' 頻率)
    ds_yearly = ds['sst'].resample(time='1YE').mean()
    ds_yearly['year'] = ds_yearly['time'].dt.year
    ds_yearly = ds_yearly.swap_dims({'time': 'year'})

    # --- 步驟 2: 定義兩個時期 ---
    # Period 1: 1985 - 2004 (20年)
    # Period 2: 2005 - 2024 (20年)
    periods = [
        {'label': 'Phase 1: 1985-2004', 'range': slice(1985, 2004)},
        {'label': 'Phase 2: 2005-2024', 'range': slice(2005, 2024)}
    ]

    # 準備畫布 (2行 1列)
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 14), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    
    # 用於存儲最後一個圖的物件，以便畫共用色標
    last_plot = None 

    print("3. 正在計算分段趨勢並繪圖...")

    for i, period in enumerate(periods):
        ax = axes[i]
        year_range = period['range']
        label = period['label']
        
        # 3.1 切片數據
        ds_subset = ds_yearly.sel(year=year_range)
        
        # 3.2 計算線性趨勢 (Polyfit)
        print(f"   -> 正在處理 {label}...")
        trend_result = ds_subset.polyfit(dim='year', deg=1)
        slope = trend_result['polyfit_coefficients'].sel(degree=1)
        
        # 轉換單位: °C / 10年
        slope_per_decade = slope * 10
        
        # 3.3 繪圖
        # set_extent: [Lon_min, Lon_max, Lat_min, Lat_max]
        ax.set_extent([112.5, 115.5, 21.0, 23.5], crs=ccrs.PlateCarree())
        
        # 添加地理特徵
        coastline = cfeature.NaturalEarthFeature('physical', 'coastline', '10m',
                                               edgecolor='black', facecolor='none', linewidth=0.8)
        ax.add_feature(coastline)
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        ax.gridlines(draw_labels=True, linestyle='--', alpha=0.5)

        # 繪製熱力圖
        # 重要：vmin 和 vmax 必須固定，兩張圖的顏色才有可比性
        # 假設範圍設為 -0.8 到 +0.8，若暖化嚴重可調大至 1.0
        last_plot = slope_per_decade.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap='RdBu_r',
            vmin=-0.8, vmax=0.8, 
            add_colorbar=False  # 先不畫個別的色標，最後統一畫
        )
        
        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.text(114.1, 22.3, 'Hong Kong', transform=ccrs.PlateCarree(), 
                fontsize=10, fontweight='bold', ha='center')

    # --- 步驟 4: 添加共用色標 ---
    # 調整佈局，留出右側空間給色標
    plt.subplots_adjust(right=0.85, hspace=0.15)
    
    # 添加色標軸 (位置: [left, bottom, width, height])
    cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7]) 
    cbar = fig.colorbar(last_plot, cax=cbar_ax)
    cbar.set_label('SST Trend (°C / Decade)', fontsize=12)

    # 總標題
    fig.suptitle('Comparison of SST Warming Trends in Hong Kong Waters\n(1985-2004 vs 2005-2024)', 
                 fontsize=16, fontweight='bold', y=0.95)

    # 保存
    output_filename = "HK_SST_Trend_Compare_Split_20Years.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    
    print("-" * 50)
    print(f"繪圖完成！圖片已保存至:\n{output_path}")
    print("-" * 50)

# ==========================================
# 參數設置
# ==========================================
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
NC_FILE = os.path.join(BASE_DIR, "OISST", "Monthly_Data", "HK_SST_Monthly_Direct_1985_2025.nc")
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots")

# 執行
if os.path.exists(NC_FILE):
    plot_split_trend_map(NC_FILE, OUTPUT_DIR)
else:
    print("錯誤：找不到 NetCDF 數據文件。")