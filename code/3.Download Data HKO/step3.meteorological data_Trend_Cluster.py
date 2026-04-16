import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- 0. 全局繪圖設置 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_context("paper", font_scale=1.4)
sns.set_style("ticks")

# --- 1. 路徑設置 ---
# 請確保這裡的路徑與您的實際環境一致
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"

# 氣象數據根目錄
HKO_DATA_DIR = os.path.join(BASE_DIR, "HKO_Official_Met_Data")

# 聚類結果文件
CLUSTER_FILE = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "station_clusters.csv")

# 圖片輸出路徑
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Meteorological_Trends")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 定義關注的時間段
START_YEAR = 1985
END_YEAR = 2025

# 定義變量與顯示標籤
MET_VARS = {
    'Temperature': 'Temperature (°C)',
    'Wind': 'Wind Speed (m/s)',
    'Humidity': 'Relative Humidity (%)',
    'Pressure': 'Mean Sea Level Pressure (hPa)'
}

# [關鍵] 顏色映射 (Cluster 1=紅, 2=藍, 3=綠)
# 鍵必須是整數 (int)，我們會在代碼中確保數據也是整數
CLUSTER_PALETTE = {1: '#D62728', 2: '#1F77B4', 3: '#2CA02C'}

# --- 2. 數據處理函數 ---

def get_station_code_from_filename(fname):
    """從文件名提取站點代碼"""
    return fname.split('_')[0]

def process_hko_data():
    """讀取、清洗氣象數據，並篩選年份 (1985-2025)"""
    print(f"Processing HKO Meteorological Data ({START_YEAR}-{END_YEAR})...")
    
    all_records = []
    folders = ['Temperature', 'Wind', 'Humidity', 'Pressure']
    
    for folder in folders:
        folder_path = os.path.join(HKO_DATA_DIR, folder)
        if not os.path.exists(folder_path):
            print(f"  [Warn] Folder not found: {folder_path}")
            continue
            
        # 只讀取已清洗的 Daily_Clean 文件
        files = [f for f in os.listdir(folder_path) if f.endswith('.csv') and "Daily_Clean" in f]
        
        for f in files:
            file_path = os.path.join(folder_path, f)
            station_code = get_station_code_from_filename(f)
            
            try:
                df = pd.read_csv(file_path)
                
                if 'Year' not in df.columns or 'Value' not in df.columns: continue
                
                # 數據類型轉換
                df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
                df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
                df = df.dropna(subset=['Year', 'Value'])
                
                # [關鍵] 年份篩選
                df = df[(df['Year'] >= START_YEAR) & (df['Year'] <= END_YEAR)]
                
                if df.empty: continue

                # 物理範圍過濾 (簡單清洗)
                if folder == 'Pressure': 
                    df = df[df['Value'] > 800] # 排除 0 或錯誤值
                elif folder == 'Humidity': 
                    df = df[(df['Value'] >= 0) & (df['Value'] <= 100)]
                
                # 計算年平均
                annual_grp = df.groupby('Year')['Value'].mean()
                
                for yr, val in annual_grp.items():
                    all_records.append({
                        'Station_Code': station_code,
                        'Year': int(yr),
                        'Variable': folder,
                        'Value': val
                    })
                    
            except Exception as e:
                pass 

    df_met = pd.DataFrame(all_records)
    
    if df_met.empty: return pd.DataFrame()
    
    # 轉置表格: 讓變量變成列名
    df_pivot = df_met.pivot_table(
        index=['Station_Code', 'Year'], 
        columns='Variable', 
        values='Value'
    ).reset_index()
    
    return df_pivot

def load_and_merge():
    """加載氣象數據與聚類結果並合併"""
    # 1. 加載氣象數據
    df_met = process_hko_data()
    if df_met.empty:
        print("Error: No meteorological data found in the specified range.")
        return pd.DataFrame()
    
    # 2. 加載聚類結果
    if not os.path.exists(CLUSTER_FILE):
        print(f"Error: Cluster file not found at {CLUSTER_FILE}")
        return pd.DataFrame()
        
    df_cluster = pd.read_csv(CLUSTER_FILE)
    df_cluster.columns = df_cluster.columns.str.strip()
    
    if 'Cluster' in df_cluster.columns:
        df_cluster.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
    
    # 查找 Station Code 列並標準化
    target_col = None
    for c in df_cluster.columns:
        if c.lower() in ['station', 'station_code', 'code', 'stn']:
            target_col = c; break
            
    if target_col:
        df_cluster.rename(columns={target_col: 'Station_Code'}, inplace=True)
        df_cluster['Station_Code'] = df_cluster['Station_Code'].astype(str).str.strip()
    else:
        print("Error: Station Code column missing in cluster file.")
        return pd.DataFrame()

    # 3. 合併 (Inner Join)
    df_merged = pd.merge(df_met, df_cluster[['Station_Code', 'Cluster_ID']], on='Station_Code', how='inner')
    
    return df_merged

# --- 3. 繪圖函數 ---

def plot_met_trends(df):
    """繪製折線圖 (Trends)"""
    if df.empty: return

    # [修復] 確保 Cluster_ID 是整數，以便在圖例中顯示正確
    try:
        df['Cluster_ID'] = df['Cluster_ID'].astype(float).astype(int)
    except: pass

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True)
    axes = axes.flatten()
    
    plot_vars = list(MET_VARS.keys())
    
    for i, var in enumerate(plot_vars):
        ax = axes[i]
        
        if var in df.columns:
            sns.lineplot(
                data=df, 
                x='Year', 
                y=var, 
                hue='Cluster_ID', 
                palette=CLUSTER_PALETTE,
                style='Cluster_ID',
                markers=True, 
                dashes=False,
                linewidth=2,
                ax=ax
            )
            
            ax.set_title(MET_VARS[var], fontsize=16, fontweight='bold')
            ax.set_ylabel("Annual Mean", fontsize=12)
            ax.set_xlabel("Year", fontsize=12)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            # 強制設置 X 軸範圍
            ax.set_xlim(START_YEAR, END_YEAR)
            
            # 圖例優化
            handles, labels = ax.get_legend_handles_labels()
            # 確保標籤顯示為 C1, C2, C3
            new_labels = [f"Cluster {l}" for l in labels]
            ax.legend(handles, new_labels, title=None, loc='best', fontsize=10)
            
        else:
            ax.set_visible(False)

    plt.suptitle(f"Meteorological Trends by Cluster ({START_YEAR}-{END_YEAR})", fontsize=22, fontweight='bold', y=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(OUTPUT_DIR, "Met_Trends_Lineplot_1985-2025.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Success] Trends plot saved: {save_path}")
    plt.close()

def plot_met_boxplots(df):
    """繪製箱線圖 (Distributions) - 已修復類型錯誤"""
    if df.empty: return

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    plot_vars = list(MET_VARS.keys())
    
    # [關鍵修復 1] 強制類型轉換：Cluster_ID 轉為 int，以匹配 CLUSTER_PALETTE 的鍵 {1, 2, 3}
    try:
        df = df.copy()
        df['Cluster_ID'] = df['Cluster_ID'].astype(float).astype(int)
    except Exception as e:
        print(f"[Error] Failed to convert Cluster_ID to integer: {e}")
        return

    for i, var in enumerate(plot_vars):
        ax = axes[i]
        
        if var in df.columns:
            subset = df.dropna(subset=[var])
            
            # [關鍵修復 2] 添加 hue 並設置 legend=False
            sns.boxplot(
                data=subset, 
                x='Cluster_ID', 
                y=var, 
                hue='Cluster_ID',     # 必須指定 hue 才能正確映射 palette
                palette=CLUSTER_PALETTE,
                width=0.5,
                legend=False,         # 關閉自動生成的圖例
                showfliers=True,
                flierprops=dict(marker='o', markersize=3, alpha=0.5),
                ax=ax
            )
            
            ax.set_title(MET_VARS[var], fontsize=16, fontweight='bold')
            ax.set_ylabel("Value", fontsize=12)
            ax.set_xlabel("Cluster", fontsize=12)
            ax.grid(axis='y', linestyle='--', alpha=0.5)
            
            # 優化 X 軸標籤
            unique_clusters = sorted(subset['Cluster_ID'].unique())
            labels_map = {1: "Low", 2: "Mid", 3: "High"}
            
            new_labels = [f"C{c}\n({labels_map.get(c, str(c))})" for c in unique_clusters]
            ax.set_xticklabels(new_labels)
            
        else:
            ax.set_visible(False)

    plt.suptitle(f"Meteorological Distributions by Cluster ({START_YEAR}-{END_YEAR})", fontsize=22, fontweight='bold', y=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    save_path = os.path.join(OUTPUT_DIR, "Met_Boxplots_1985-2025.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Success] Boxplots saved: {save_path}")
    plt.close()

# --- 主程序 ---
if __name__ == "__main__":
    # 1. 讀取數據
    df_final = load_and_merge()
    
    if not df_final.empty:
        # 顯示基本信息以確認
        print(f"Data Range: {df_final['Year'].min()} - {df_final['Year'].max()}")
        print(f"Clusters found: {sorted(df_final['Cluster_ID'].unique())}")
        
        # 2. 繪圖
        plot_met_trends(df_final)
        plot_met_boxplots(df_final)
        
        print("\nAll plots generated successfully.")
    else:
        print("Data processing failed. Please check paths and file contents.")