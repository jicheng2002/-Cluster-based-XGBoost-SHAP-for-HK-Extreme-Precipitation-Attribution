import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

# --- 0. 全局設置 (字體修正) ---
# [關鍵修改] 1. 先設定 Seaborn 風格
sns.set_style("white")

# [關鍵修改] 2. 後設定 Matplotlib 參數，並使用 update 強制覆蓋
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.unicode_minus": False,
    # 進一步細化字體大小，確保學術風格
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12
})

# --- 1. 路徑設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
INDICES_DIR = os.path.join(BASE_DIR, "Precipitation", "Pre_Index")
# 這裡是讀取聚類結果 CSV 的路徑
CLUSTER_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "Period_Comparison")

# 輸出路徑
OUTPUT_PLOT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Boxplots_Comparison")
os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

# 定義時期
PERIODS = {
    "Period1": (1985, 2005),
    "Period2": (2005, 2025)
}

# 9個指標
INDICES = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']

# --- 2. 輔助函數 ---
def get_station_code(filename):
    """從檔名提取站點代碼 (增強版)"""
    match1 = re.search(r'rf_([A-Z0-9]+)_hourly\.csv', filename, re.IGNORECASE)
    if match1: return match1.group(1).upper()
    
    match2 = re.search(r'rfhourly([A-Z0-9]+)\.csv', filename, re.IGNORECASE)
    if match2: return match2.group(1).upper()
    
    match3 = re.search(r'^([A-Z0-9]{2,4})\.csv$', filename, re.IGNORECASE)
    if match3: return match3.group(1).upper()
    
    return None

def reorder_clusters_by_intensity(df_long):
    """
    [功能找回] 根據指標的平均強度，重新排列 Cluster ID (1=Low, 2=Mid, 3=High)
    """
    print("   -> Reordering clusters from Low to High intensity...")
    
    # 計算每個 Cluster 的綜合強度
    cluster_means = df_long.groupby(['Cluster', 'Index_Name'])['Value'].mean().unstack()
    cluster_norm = (cluster_means - cluster_means.mean()) / cluster_means.std()
    intensity_score = cluster_norm.sum(axis=1).sort_values()
    
    print(f"      Scores: {intensity_score.to_dict()}")
    
    # 建立映射: Rank 1 -> Cluster 1, Rank 2 -> Cluster 2, Rank 3 -> Cluster 3
    mapping = {old_id: new_id for new_id, old_id in enumerate(intensity_score.index, 1)}
    
    print(f"      Mapping (Old->New): {mapping}")
    
    # 應用映射
    df_long['Cluster'] = df_long['Cluster'].map(mapping)
    return df_long

def load_combined_data(period_name, start_year, end_year):
    """
    讀取指定時期的所有指標數據，並與聚類結果合併
    """
    print(f"\n--- Loading data for {period_name} ({start_year}-{end_year}) ---")
    
    cluster_file = f"Cluster_{period_name}_{start_year}_{end_year}.csv"
    cluster_path = os.path.join(CLUSTER_DIR, cluster_file)
    
    if not os.path.exists(cluster_path):
        print(f"[Error] Cluster file not found: {cluster_path}")
        return None

    df_cluster = pd.read_csv(cluster_path)
    
    # 強制轉換 Cluster 為 int
    if 'Cluster' in df_cluster.columns:
        df_cluster['Cluster'] = df_cluster['Cluster'].astype(int)
    
    # 確保列名
    if 'Station_Code' not in df_cluster.columns:
        if 'Station' in df_cluster.columns:
            df_cluster.rename(columns={'Station': 'Station_Code'}, inplace=True)
        else:
            return None
            
    valid_stations = set(df_cluster['Station_Code'].unique())
    print(f"-> Found {len(valid_stations)} stations in cluster file.")
    
    all_data = []
    for idx_name in INDICES:
        idx_folder = os.path.join(INDICES_DIR, idx_name)
        if not os.path.exists(idx_folder): continue
        
        for f in os.listdir(idx_folder):
            if not f.endswith(".csv"): continue
            
            code = get_station_code(f)
            if not code or code not in valid_stations: continue
            
            try:
                df = pd.read_csv(os.path.join(idx_folder, f))
                df.columns = df.columns.str.strip()
                
                if 'Year' in df.columns and idx_name in df.columns:
                    df_p = df[(df['Year'] >= start_year) & (df['Year'] <= end_year)]
                    if not df_p.empty:
                        for val in df_p[idx_name].values:
                            all_data.append({
                                'Station_Code': code,
                                'Index_Name': idx_name,
                                'Value': val
                            })
            except: pass

    if not all_data:
        print("[Error] No valid precipitation data found.")
        return None

    df_long = pd.DataFrame(all_data)
    
    # 合併
    df_final = pd.merge(df_long, df_cluster[['Station_Code', 'Cluster']], on='Station_Code', how='inner')
    
    # [關鍵] 執行排序
    df_final = reorder_clusters_by_intensity(df_final)
    
    return df_final

def plot_3x3_boxplots(df, period_name, start_year, end_year):
    """
    繪製 3x3 箱線圖
    """
    if df is None or df.empty: return

    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    fig.suptitle(f'{period_name} ({start_year}-{end_year})', 
                 fontsize=24, fontweight='bold', fontname='Times New Roman', y=0.95)
    
    axes = axes.flatten()
    
    custom_palette = {
        1: "#C6DBEF", # 淺藍 (Low)
        2: "#4292C6", # 中藍 (Mid)
        3: "#08306B"  # 深藍 (High)
    }

    for i, idx_name in enumerate(INDICES):
        ax = axes[i]
        data_subset = df[df['Index_Name'] == idx_name]
        
        if data_subset.empty:
            ax.text(0.5, 0.5, "No Data", ha='center', va='center')
            continue

        counts = data_subset['Cluster'].value_counts().sort_index()
        
        # 繪圖
        sns.boxplot(
            data=data_subset,
            x='Cluster',
            y='Value',
            hue='Cluster',
            legend=False,
            palette=custom_palette,
            width=0.6,
            ax=ax,
            showfliers=True, 
            linewidth=1.2,
            flierprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 3}
        )
        
        # 設置標題和標籤，顯式指定字體以防萬一
        ax.set_title(idx_name, fontsize=18, fontname='Times New Roman')
        ax.set_ylabel("Value", fontsize=14, fontname='Times New Roman')
        
        # X 軸標籤 (包含 n=xxx)
        current_labels = [int(l.get_text()) for l in ax.get_xticklabels()]
        new_labels = []
        for cl in current_labels:
            n = counts.get(cl, 0)
            tag = "Low" if cl==1 else "Mid" if cl==2 else "High"
            new_labels.append(f"Cluster {cl}\n({tag})\n(n={n})")
        
        ax.set_xticklabels(new_labels, fontsize=12, fontname='Times New Roman')
        ax.set_xlabel("Region Type", fontsize=14, fontname='Times New Roman')
        
        # 設置刻度字體
        for tick in ax.get_yticklabels():
            tick.set_fontname("Times New Roman")
        
        sns.despine(ax=ax)

    plt.tight_layout(rect=[0, 0, 1, 0.95]) 
    
    save_path = os.path.join(OUTPUT_PLOT_DIR, f"Boxplots_{period_name}_Sorted.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {save_path}")
    plt.close()

# --- 3. 主程序 ---
if __name__ == "__main__":
    print(f"Output Directory: {OUTPUT_PLOT_DIR}")
    
    for p_name, (start, end) in PERIODS.items():
        df_combined = load_combined_data(p_name, start, end)
        plot_3x3_boxplots(df_combined, p_name, start, end)
        
    print("\nAll boxplots generated successfully.")