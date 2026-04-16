import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- 1. 路徑設置 ---
METRICS_CSV_PATH = r"D:\A-Projects\Extreme Precipitation HK Project\Landuse HKSAR\HKSAR_Landscape_Metrics_FINAL_NumPy.csv"
CLUSTER_CSV_PATH = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Regional_Classification\station_clusters.csv"
OUTPUT_PLOT_DIR = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Urbanization_Trends"
os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

# --- 2. 繪圖風格設置 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_context("paper", font_scale=1.4)
sns.set_style("ticks")

def load_all_data():
    """加載並合併數據"""
    # 1. 加載指標數據
    if not os.path.exists(METRICS_CSV_PATH):
        print(f"Error: Metrics file not found at {METRICS_CSV_PATH}")
        return pd.DataFrame()
    
    df_met = pd.read_csv(METRICS_CSV_PATH)
    df_met.columns = df_met.columns.str.strip()
    
    # 2. 加載聚類數據
    if not os.path.exists(CLUSTER_CSV_PATH):
        print(f"Error: Cluster file not found at {CLUSTER_CSV_PATH}")
        return pd.DataFrame()
    
    df_cluster = pd.read_csv(CLUSTER_CSV_PATH)
    df_cluster.columns = df_cluster.columns.str.strip()
    
    # 標準化站點欄位
    potential_names = ['Station_Code', 'Station', 'Code', 'Stn_Code']
    for name in potential_names:
        if name in df_cluster.columns:
            df_cluster.rename(columns={name: 'Station_Code'}, inplace=True)
            break
            
    if 'Cluster' in df_cluster.columns:
        df_cluster.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
    elif 'Cluster_ID' not in df_cluster.columns:
        print("Error: Could not find 'Cluster' or 'Cluster_ID' column.")
        return pd.DataFrame()

    # 3. 合併數據
    df_merged = pd.merge(df_met, df_cluster[['Station_Code', 'Cluster_ID']], on='Station_Code', how='inner')
    
    # 轉換為分類標籤並排序
    df_merged['Cluster Label'] = df_merged['Cluster_ID'].apply(lambda x: f"Cluster {int(x)}")
    df_merged = df_merged.sort_values('Cluster_ID')
    
    return df_merged

def plot_boxplot_3x2(df):
    """繪製 3x2 Boxplot 組圖"""
    if df.empty: return

    buffers = [1, 3, 5]
    n_rows = len(buffers)
    
    # 創建畫布
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 18))
    
    # 定義顏色 (與之前的折線圖保持一致)
    custom_palette = {"Cluster 1": "#D75C5C", "Cluster 2": "#3B7EA1", "Cluster 3": "#4DAF4A"} # 紅藍綠風格，類似您之前的箱線圖
    # 或者使用之前的: {"Cluster 1": "#4169E1", "Cluster 2": "#FF8C00", "Cluster 3": "#228B22"}

    print("Generating 3x2 Boxplots...")

    for i, b_km in enumerate(buffers):
        sub_df = df[df['Buffer_km'] == b_km]
        
        if sub_df.empty: continue

        # --- 左列: UR Boxplot ---
        ax_ur = axes[i, 0]
        sns.boxplot(
            data=sub_df, x='Cluster Label', y='UR', 
            palette=custom_palette, width=0.6, showfliers=True,
            ax=ax_ur
        )
        ax_ur.set_title(f"Urban Ratio (UR) - {b_km}km Buffer", fontsize=16, fontweight='bold')
        ax_ur.set_ylabel("Urban Ratio (%)", fontsize=14, fontweight='bold')
        ax_ur.set_xlabel("")
        ax_ur.grid(axis='y', linestyle='--', alpha=0.5)

        # --- 右列: PD Boxplot ---
        ax_pd = axes[i, 1]
        sns.boxplot(
            data=sub_df, x='Cluster Label', y='PD', 
            palette=custom_palette, width=0.6, showfliers=True,
            ax=ax_pd
        )
        ax_pd.set_title(f"Patch Density (PD) - {b_km}km Buffer", fontsize=16, fontweight='bold')
        ax_pd.set_ylabel("Patch Density (No./ha)", fontsize=14, fontweight='bold')
        ax_pd.set_xlabel("")
        ax_pd.grid(axis='y', linestyle='--', alpha=0.5)
        
        # 僅在最後一行顯示 X 軸標籤
        if i == n_rows - 1:
            ax_ur.set_xlabel("Cluster", fontsize=14, fontweight='bold')
            ax_pd.set_xlabel("Cluster", fontsize=14, fontweight='bold')

    plt.tight_layout()
    
    # 保存圖片
    save_path = os.path.join(OUTPUT_PLOT_DIR, "Urbanization_Boxplots_3x2.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Success] Boxplot saved to: {save_path}")
    plt.show()

# --- 主程序 ---
if __name__ == "__main__":
    df_all = load_all_data()
    plot_boxplot_3x2(df_all)