import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string # 【新增】用於生成字母

# --- 0. 全局設置 (學術風格) ---
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 16,
    "axes.unicode_minus": False,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14
})

# --- 1. 路徑設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
# 景觀特徵數據
LANDSCAPE_FILE = os.path.join(BASE_DIR, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
# 40年總體聚類結果 (請確保此路徑指向你 40 年的聚類文件)
CLUSTER_FILE = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "station_clusters.csv")
# 輸出路徑
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Urban_Trend_Lines")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定義要繪製的指標與緩衝區
METRICS = {'UR': 'Urban Ratio', 'PD': 'Patch Density'}
BUFFERS = [1, 3, 5]

# --- 2. 數據處理函數 ---
def load_and_merge_data():
    print("正在讀取數據...")
    
    # 1. 讀取並清理景觀數據
    df_urban = pd.read_csv(LANDSCAPE_FILE)
    df_urban.columns = df_urban.columns.str.strip()
    
    # 統一 Station_Code 格式
    if 'Station_Code' not in df_urban.columns:
        possible_names = ['Station_Co', 'Station', 'ID']
        for name in possible_names:
            if name in df_urban.columns:
                df_urban.rename(columns={name: 'Station_Code'}, inplace=True)
                break
    df_urban['Station_Code'] = df_urban['Station_Code'].astype(str).str.upper().str.strip()
    
    # 篩選 1km, 3km, 5km 緩衝區
    df_urban_filtered = df_urban[df_urban['Buffer_km'].isin(BUFFERS)].copy()

    # 2. 讀取並清理聚類數據
    df_cluster = pd.read_csv(CLUSTER_FILE)
    df_cluster.columns = df_cluster.columns.str.strip()
    df_cluster['Station_Code'] = df_cluster['Station_Code'].astype(str).str.upper().str.strip()

    # 3. 合併數據
    df_merged = pd.merge(df_urban_filtered, df_cluster[['Station_Code', 'Cluster']], on='Station_Code', how='inner')
    
    if df_merged.empty:
        print("警告：數據合併後為空，請檢查 Station_Code 格式是否一致！")
    else:
        print(f"成功合併數據，包含 {df_merged['Station_Code'].nunique()} 個站點，從 {df_merged['Year'].min()} 到 {df_merged['Year'].max()} 年。")
        
    return df_merged

# --- 3. 繪圖主程序 ---
def plot_40yr_urban_trend_all_buffers():
    df_plot = load_and_merge_data()
    if df_plot.empty: return

    # 創建 2x3 畫布 (行: Metrics, 列: Buffers)
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(22, 12), constrained_layout=True)
    
    # --- 【修改點】定義 Cluster 顏色 (與地圖保持一致的漸層藍色) ---
    custom_palette = {1: "#C6DBEF", 2: "#4292C6", 3: "#08306B"}
    # -------------------------------------------------------------
    
    # 獲取所有存在的 Cluster
    unique_clusters = sorted(df_plot['Cluster'].dropna().unique())
    
    # 獲取小寫字母列表 ['a', 'b', 'c', 'd', 'e', 'f']
    letters = string.ascii_lowercase 

    # 外層迴圈：遍歷指標 (UR, PD) -> 對應 Rows
    for row_idx, (m_key, m_name) in enumerate(METRICS.items()):
        # 內層迴圈：遍歷緩衝區 (1km, 3km, 5km) -> 對應 Cols
        for col_idx, buf in enumerate(BUFFERS):
            ax = axes[row_idx, col_idx]
            
            # 篩選當前緩衝區的數據
            df_subset = df_plot[df_plot['Buffer_km'] == buf]

            # 繪製折線圖與 95% 信賴區間
            sns.lineplot(
                data=df_subset, 
                x='Year', 
                y=m_key, 
                hue='Cluster', 
                palette=custom_palette,
                hue_order=unique_clusters,
                linewidth=2.5,
                marker='o',       
                markersize=5,
                errorbar='ci',    
                ax=ax
            )
            
            # --- 添加左上角標註 a, b, c, d, e, f ---
            plot_idx = row_idx * len(BUFFERS) + col_idx
            letter = letters[plot_idx]
            # 設置半透明白色背景框，防止字母被網格或折線遮擋
            bbox_props = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)
            ax.text(0.03, 0.95, letter, transform=ax.transAxes,
                    fontsize=24, fontweight='bold', va='top', ha='left', 
                    bbox=bbox_props, zorder=20)
            
            # 設置標題
            ax.set_title(f"{m_name} ({buf}km Buffer)", fontweight='bold', pad=15)
            
            # 設置 X/Y 軸標籤與刻度顯示邏輯
            if row_idx == 1:
                ax.set_xlabel("Year")
            else:
                ax.set_xlabel("")
                ax.set_xticklabels([])
                
            if col_idx == 0:
                ax.set_ylabel(m_name)
            else:
                ax.set_ylabel("")

            # 設置 X 軸刻度範圍，每 5 年顯示一次
            min_year, max_year = int(df_plot['Year'].min()), int(df_plot['Year'].max())
            ax.set_xticks(range(min_year, max_year + 1, 5))
            ax.set_xlim(min_year, max_year)
            
            # 網格和邊框優化
            for spine in ax.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.2)
            ax.grid(axis='y', linestyle='--', alpha=0.6)
            ax.grid(axis='x', linestyle='--', alpha=0.3)

            # 整理圖例：只在 [0, 0] 第一個子圖顯示，其餘移除
            if row_idx == 0 and col_idx == 0:
                handles, labels = ax.get_legend_handles_labels()
                new_labels = [f"Region {lbl}" for lbl in labels] # 順便幫你把 Cluster 改成了 Region 以統一稱呼
                ax.legend(handles, new_labels, title="Region Type", loc='lower right', framealpha=0.9)
            else:
                if ax.get_legend() is not None:
                    ax.get_legend().remove()

    # 保存圖片
    save_path = os.path.join(OUTPUT_DIR, "Urban_Metrics_40yr_Trend_All_Buffers_by_Cluster.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[成功] 折線圖已保存至: {save_path}")
    plt.close()

if __name__ == "__main__":
    plot_40yr_urban_trend_all_buffers()