import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

# --- 0. 全局設置 ---
sns.set_style("white")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.unicode_minus": False,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12
})

# --- 1. 路徑設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
# 地形數據路徑
TERRAIN_FILE = os.path.join(BASE_DIR, "Terrain_HK", "Terrain_Statistics_Output_v3.csv")
# 聚類結果路徑 (讀取分時期的聚類文件)
CLUSTER_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "Period_Comparison")
# 圖片輸出路徑
OUTPUT_PLOT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Boxplots_Comparison")
os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

# 定義時期
PERIODS = {
    "Period1": (1985, 2004), # 注意年份需與文件名一致
    "Period2": (2005, 2025)
}

# 兩個地形指標
METRICS = {
    'Elevation': 'Elev_mean', # 關鍵字匹配
    'Slope': 'Slope_mean'
}

# --- 2. 數據處理函數 ---

def get_station_code_clean(df):
    """標準化 Station Code 列名"""
    df.columns = df.columns.str.strip()
    possible_names = ['Station_Co', 'Station', 'ID', 'Station_ID', 'Code']
    if 'Station_Code' not in df.columns:
        for name in possible_names:
            match = next((c for c in df.columns if c.lower() == name.lower()), None)
            if match:
                df.rename(columns={match: 'Station_Code'}, inplace=True)
                return df
    return df

def load_terrain_data():
    """讀取地形數據並篩選 3km 緩衝區指標"""
    if not os.path.exists(TERRAIN_FILE):
        print(f"[Error] Terrain file not found: {TERRAIN_FILE}")
        return pd.DataFrame()
    
    df = pd.read_csv(TERRAIN_FILE)
    df = get_station_code_clean(df)
    
    # 自動尋找 3km 的 Elevation 和 Slope 列
    target_cols = {'Station_Code': 'Station_Code'}
    
    for metric_label, keyword in METRICS.items():
        # 尋找包含關鍵字且包含 "3km" 的列
        found_col = next((c for c in df.columns if keyword in c and "3km" in c), None)
        if found_col:
            target_cols[found_col] = metric_label
        else:
            print(f"[Warn] Could not find column for {metric_label} with '3km'")
            
    if len(target_cols) < 3: # 至少要有 ID, Elev, Slope
        print("[Error] Missing terrain columns.")
        return pd.DataFrame()
        
    df_out = df[list(target_cols.keys())].rename(columns=target_cols)
    return df_out

def load_cluster_info(period_name, start_year, end_year):
    """讀取指定時期的聚類文件"""
    cluster_file = f"Cluster_{period_name}_{start_year}_{end_year}.csv"
    path = os.path.join(CLUSTER_DIR, cluster_file)
    
    if not os.path.exists(path):
        # 嘗試尋找文件名近似的文件 (容錯年份)
        files = os.listdir(CLUSTER_DIR)
        match = next((f for f in files if f.startswith(f"Cluster_{period_name}")), None)
        if match:
            path = os.path.join(CLUSTER_DIR, match)
            print(f" -> Found fuzzy match: {match}")
        else:
            print(f"[Error] Cluster file not found for {period_name}")
            return pd.DataFrame()
            
    df = pd.read_csv(path)
    df = get_station_code_clean(df)
    return df[['Station_Code', 'Cluster']]

# --- 3. 繪圖函數 (2x2 佈局) ---

def plot_terrain_boxplots_2x2(terrain_df):
    """
    繪製 2行 x 2列 的箱線圖
    行: Period 1, Period 2
    列: Elevation, Slope
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    
    # === 【顏色修改】學術漸變藍色 (Region 1=淺藍, 2=中藍, 3=深藍) ===
    custom_palette = {1: "#C6DBEF", 2: "#4292C6", 3: "#08306B"}
    # ==============================================================
    
    # 遍歷時期 (行)
    for row_idx, (p_name, (start, end)) in enumerate(PERIODS.items()):
        # 1. 獲取該時期的聚類
        df_cluster = load_cluster_info(p_name, start, end)
        if df_cluster.empty: continue
        
        # 2. 合併地形數據
        df_plot = pd.merge(terrain_df, df_cluster, on='Station_Code', how='inner')
        
        # 統計樣本數
        counts = df_plot['Cluster'].value_counts().sort_index()
        
        # 遍歷指標 (列)
        metrics_list = ['Elevation', 'Slope']
        units = ['(m)', '(degrees)']
        
        for col_idx, metric in enumerate(metrics_list):
            ax = axes[row_idx, col_idx]
            
            sns.boxplot(
                data=df_plot,
                x='Cluster',
                y=metric,
                hue='Cluster',
                palette=custom_palette,
                width=0.5,
                ax=ax,
                linewidth=1.2,
                showfliers=True,
                legend=False,
                # 將離群點改為低調的灰色菱形，保持與之前圖表風格一致
                flierprops={"marker": "d", "markersize": 5, "markerfacecolor": "gray", "markeredgecolor": "none"}
            )
            
            # --- 【新增】左上角標註 a, b, c, d ---
            letter = chr(97 + row_idx * 2 + col_idx) # 計算對應字母
            ax.set_title(letter, loc='left', fontsize=20, fontweight='bold')
            
            # 設置置中標題 (僅在第一行顯示變量名稱)
            if row_idx == 0:
                ax.set_title(f"{metric} {units[col_idx]}", loc='center', fontsize=18, fontweight='bold', pad=15)
            
            # Y軸標籤
            if col_idx == 0:
                ax.set_ylabel(f"{p_name}\n({start}-{end})", fontsize=16, fontweight='bold')
            else:
                ax.set_ylabel("")
            
            # X軸標籤 (含樣本數，統一改稱 Region)
            new_labels = []
            for cl in sorted(df_plot['Cluster'].unique()):
                n = counts.get(cl, 0)
                new_labels.append(f"Region {cl}\n(n={n})")
                
            ax.set_xticklabels(new_labels, fontsize=14)
            # 只有在最後一行才顯示 X 軸主標籤
            ax.set_xlabel("Region Type" if row_idx == 1 else "", fontsize=14, fontweight='bold')
            
            # 確保邊框為黑色
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.2)
                
            # 美化
            sns.despine(ax=ax)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            ax.grid(axis='x', visible=False)

    # 總標題 (如果不需要可以註解掉，學術論文有時直接用圖說)
    # fig.suptitle("Comparison of Terrain Characteristics by Region and Period", 
    #              fontsize=22, fontweight='bold', y=1.03)
    
    # 保存為 JPG
    save_path = os.path.join(OUTPUT_PLOT_DIR, "Terrain_Boxplots_2x2_Comparison.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[Success] Plot saved to: {save_path}")
    plt.close()

# --- 主程序 ---
if __name__ == "__main__":
    print("=== Generating Terrain Boxplots by Period ===")
    
    # 1. 讀取地形數據 (靜態)
    df_terrain = load_terrain_data()
    
    if not df_terrain.empty:
        print(f"Loaded terrain data for {len(df_terrain)} stations.")
        
        # 2. 繪圖
        plot_terrain_boxplots_2x2(df_terrain)
    else:
        print("Failed to load terrain data.")