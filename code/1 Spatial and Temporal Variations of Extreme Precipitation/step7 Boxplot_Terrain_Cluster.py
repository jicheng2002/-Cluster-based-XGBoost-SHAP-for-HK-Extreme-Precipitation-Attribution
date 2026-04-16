import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 0. 全局繪圖設置 (學術風格) ---
sns.set_style("ticks") 
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 16, 
    "axes.unicode_minus": False,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.grid": True, 
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

# --- 1. 路徑設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
TERRAIN_FILE = os.path.join(BASE_DIR, "Terrain_HK", "Terrain_Statistics_Output_v3.csv")
CLUSTER_FILE = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "station_clusters.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Terrain_Analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定義要畫的變量 
METRICS = {
    'Mean Elevation (m)': 'Elev_mean', 
    'Mean Slope (deg)': 'Slope_mean'
}

# 學術漸變藍色 (Region 1=淺藍, 2=中藍, 3=深藍)
CLUSTER_PALETTE = {1: "#C6DBEF", 2: "#4292C6", 3: "#08306B"}

# --- 2. 數據處理函數 ---
def clean_station_columns(df):
    df.columns = df.columns.str.strip()
    variations = ['Station_Co', 'Station', 'ID', 'Stn_Code', 'Code', 'Station_ID']
    if 'Station_Code' not in df.columns:
        for v in variations:
            match = next((c for c in df.columns if c.lower() == v.lower()), None)
            if match:
                df.rename(columns={match: 'Station_Code'}, inplace=True)
                break
    return df

def load_data():
    if not os.path.exists(CLUSTER_FILE):
        print(f"[Error] Cluster file not found: {CLUSTER_FILE}")
        return pd.DataFrame()
    
    df_c = pd.read_csv(CLUSTER_FILE)
    df_c = clean_station_columns(df_c)
    
    if 'Cluster' not in df_c.columns and 'Cluster_ID' in df_c.columns:
        df_c.rename(columns={'Cluster_ID': 'Cluster'}, inplace=True)
    if 'Cluster' not in df_c.columns:
        return pd.DataFrame()

    df_c = df_c[['Station_Code', 'Cluster']]

    if not os.path.exists(TERRAIN_FILE):
        print(f"[Error] Terrain file not found: {TERRAIN_FILE}")
        return pd.DataFrame()
    
    df_t = pd.read_csv(TERRAIN_FILE)
    df_t = clean_station_columns(df_t)
    
    cols_map = {'Station_Code': 'Station_Code'}
    for display_name, keyword in METRICS.items():
        found = next((c for c in df_t.columns if keyword in c and '3km' in c), None)
        if found:
            cols_map[found] = display_name
    
    if len(cols_map) < 3: 
        return pd.DataFrame()
    
    df_t = df_t[list(cols_map.keys())].rename(columns=cols_map)
    df_merged = pd.merge(df_t, df_c, on='Station_Code', how='inner')
    return df_merged

# --- 3. 繪圖函數 ---
def plot_terrain_overall(df):
    try:
        df['Cluster'] = df['Cluster'].astype(int)
    except ValueError:
        print("[Error] Cluster column contains non-numeric values.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    
    unique_clusters = sorted(df['Cluster'].unique())
    counts = df['Cluster'].value_counts().sort_index()
    metrics_list = list(METRICS.keys()) 
    
    for i, metric in enumerate(metrics_list):
        ax = axes[i]
        
        sns.boxplot(
            data=df, 
            x='Cluster', 
            y=metric, 
            hue='Cluster', 
            palette=CLUSTER_PALETTE,
            legend=False, 
            width=0.4, 
            linewidth=1.0, 
            ax=ax,
            showfliers=True,
            flierprops={"marker": "d", "markersize": 6, "markerfacecolor": "gray", "markeredgecolor": "none"}
        )
        
        # --- 【新增】左上角字母標註 a, b ---
        letter = chr(97 + i) # 97 對應 'a', 98 對應 'b'
        ax.set_title(letter, loc='left', fontsize=20, fontweight='bold', pad=15)
        # 中間的變量標題
        ax.set_title(metric, loc='center', fontsize=18, fontweight='bold', pad=15)
        
        ax.set_ylabel(metric if i == 0 else "") 
        ax.set_xlabel("")
        
        labels = [f"Region {c}\n(n={counts.get(c, 0)})" for c in unique_clusters]
        ax.set_xticklabels(labels, fontweight='normal')
        
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(1.2)
        
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.grid(axis='x', linestyle='--', alpha=0.2)
    
    save_path = os.path.join(OUTPUT_DIR, "Overall_Terrain_Boxplot_Blue_Monochrome.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[成功] 箱線圖已保存至: {save_path}")
    plt.close()

if __name__ == "__main__":
    print("Loading data...")
    df_final = load_data()
    
    if not df_final.empty:
        print(f"Data ready. Total stations matched: {len(df_final)}")
        plot_terrain_overall(df_final)