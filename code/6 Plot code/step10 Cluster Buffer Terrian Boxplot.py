import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 

# ==========================================
# 資料清理輔助函數
# ==========================================
def get_station_code_clean(df):
    """標準化 Station Code 列名，自動應對各種可能的命名方式"""
    df.columns = df.columns.str.strip()
    possible_names = ['Station_Co', 'Station', 'ID', 'Station_ID', 'Code', 'Station_Code']
    if 'Station_Code' not in df.columns:
        for name in possible_names:
            match = next((c for c in df.columns if c.lower() == name.lower()), None)
            if match:
                df.rename(columns={match: 'Station_Code'}, inplace=True)
                return df
    return df

# ==========================================
# 核心繪圖函數 (2x3 地形緩衝區比較)
# ==========================================
def plot_terrain_buffer_boxplots(
    cluster_file_path,
    terrain_file_path,
    output_figure_path
):
    print("Starting 2x3 terrain buffer box plots generation...")

    # --- 1. 學術字體與主題設定 ---
    sns.set_theme(
        style="whitegrid",
        font='serif',
        rc={ 
            'font.serif': ['Times New Roman'], 
            'font.size': 18,                  
            'axes.labelsize': 16,             
            'xtick.labelsize': 14,            
            'ytick.labelsize': 16,            
            'axes.titlesize': 18,
            'figure.titlesize': 22
        }
    )

    # --- 2. 讀取並清理聚類結果 ---
    try:
        df_clusters = pd.read_csv(cluster_file_path)
        df_clusters = get_station_code_clean(df_clusters)
        if 'Station_Code' not in df_clusters.columns or 'Cluster' not in df_clusters.columns:
            raise ValueError("Cluster file missing 'Station_Code' or 'Cluster' column.")
        
        df_clusters['Station_Code'] = df_clusters['Station_Code'].astype(str).str.upper().str.strip()
    except Exception as e:
        print(f"Error loading cluster file: {e}")
        return

    # --- 3. 讀取並清理地形數據 ---
    try:
        df_terrain = pd.read_csv(terrain_file_path)
        df_terrain = get_station_code_clean(df_terrain)
        df_terrain['Station_Code'] = df_terrain['Station_Code'].astype(str).str.upper().str.strip()
    except Exception as e:
        print(f"Error loading terrain file: {e}")
        return

    # --- 4. 數據合併與型別轉換 ---
    df_merged = pd.merge(df_terrain, df_clusters, on='Station_Code', how='inner')
    if df_merged.empty:
        print("Error: No overlapping stations between terrain data and cluster data.")
        return
        
    # 【修復重點】：強制將 Cluster 轉換為整數，解決字串 '1' 找不到整數鍵值 1 的 ValueError
    df_merged['Cluster'] = df_merged['Cluster'].astype(int)
        
    unique_clusters_in_data = sorted(df_merged['Cluster'].unique())
    n_obs = df_merged.groupby('Cluster').size().to_dict()

    # --- 5. 定義繪圖矩陣 (2x3) ---
    METRICS = {
        'Elevation': {'keyword': 'Elev_mean', 'unit': '(m)'},
        'Slope': {'keyword': 'Slope_mean', 'unit': '(°)'}
    }
    BUFFERS = ['1km', '3km', '5km']
    
    # 顏色修改 (學術漸變藍色)
    custom_palette = {1: "#C6DBEF", 2: "#4292C6", 3: "#08306B"}
    
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 12))

    for row_idx, (metric_name, metric_info) in enumerate(METRICS.items()):
        keyword = metric_info['keyword']
        unit = metric_info['unit']
        
        for col_idx, buffer_str in enumerate(BUFFERS):
            ax = axes[row_idx, col_idx]
            
            target_col = next((c for c in df_merged.columns if keyword in c and buffer_str in c), None)

            plot_letter = chr(97 + row_idx * 3 + col_idx)

            if target_col is None:
                ax.set_title(plot_letter, loc='left', fontsize=18, fontweight='bold')
                ax.set_title(f"{metric_name} {buffer_str}\n(Data Missing)", loc='center')
                ax.set_xticks([]); ax.set_yticks([])
                continue

            # 【修復重點】：加回新版 Seaborn 要求的 hue='Cluster' 和 legend=False
            sns.boxplot(
                x='Cluster', y=target_col, data=df_merged, ax=ax,
                order=unique_clusters_in_data,
                palette=custom_palette, 
                hue='Cluster', 
                legend=False,
                showfliers=True,
                flierprops=dict(marker='d', markersize=4, markerfacecolor='gray', markeredgecolor='none'),
                linewidth=1.2,
                width=0.6
            )

            # --- 設定標題與序號 ---
            ax.set_title(plot_letter, loc='left', fontsize=20, fontweight='bold')
            ax.set_title(f"{metric_name} ({buffer_str})", loc='center', fontweight='bold', pad=10)
            
            # X 軸標籤只在最下面一行顯示
            if row_idx == 1:
                ax.set_xlabel("Region Type (Cluster)", fontweight='bold')
                ax.set_xticklabels([f'Region {cl}\n(n={n_obs.get(cl, 0)})' for cl in unique_clusters_in_data])
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])

            # Y 軸標籤只在最左邊一列顯示單位
            if col_idx == 0:
                ax.set_ylabel(f"{metric_name} {unit}", fontweight='bold')
            else:
                ax.set_ylabel("")

            # 美化與統一格式
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.2)

            ax.tick_params(colors='black', labelsize=14)
            ax.grid(axis='y', linestyle='--', alpha=0.5) 
            ax.grid(axis='x', visible=False)            
    plt.tight_layout(rect=[0, 0, 1, 0.94]) 
    # --- 6. 存檔 ---
    try:
        os.makedirs(os.path.dirname(output_figure_path), exist_ok=True)
        plt.savefig(output_figure_path, dpi=300, bbox_inches='tight')
        print(f"\n[Success] 2x3 Terrain box plot saved to: {output_figure_path}")
    except Exception as e:
        print(f"Error saving figure: {e}")
        
    plt.close(fig)

# ==========================================
# 執行入口
# ==========================================
if __name__ == "__main__":
    BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
    
    cluster_csv = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "station_clusters.csv")
    terrain_csv = os.path.join(BASE_DIR, "Terrain_HK", "Terrain_Statistics_Output_v3.csv")
    
    output_png_terrain_2x3 = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Terrain_Boxplots_Buffers.jpg")
    
    plot_terrain_buffer_boxplots(
        cluster_file_path=cluster_csv,
        terrain_file_path=terrain_csv,
        output_figure_path=output_png_terrain_2x3
    )