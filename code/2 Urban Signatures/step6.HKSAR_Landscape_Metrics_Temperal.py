import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import pymannkendall as mk  # 用於趨勢檢驗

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
    """一次性加載所有緩衝區的數據並與聚類結果合併"""
    if not os.path.exists(METRICS_CSV_PATH):
        print(f"Error: Metrics file not found at {METRICS_CSV_PATH}")
        return pd.DataFrame()
    
    df_met = pd.read_csv(METRICS_CSV_PATH)
    df_met.columns = df_met.columns.str.strip()
    
    if not os.path.exists(CLUSTER_CSV_PATH):
        print(f"Error: Cluster file not found at {CLUSTER_CSV_PATH}")
        return pd.DataFrame()
    
    df_cluster = pd.read_csv(CLUSTER_CSV_PATH)
    df_cluster.columns = df_cluster.columns.str.strip()
    
    # 標準化站點欄位名
    potential_names = ['Station_Code', 'Station', 'Code', 'Stn_Code']
    for name in potential_names:
        if name in df_cluster.columns:
            df_cluster.rename(columns={name: 'Station_Code'}, inplace=True)
            break
            
    if 'Cluster' in df_cluster.columns:
        df_cluster.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
    
    # 合併數據
    df_merged = pd.merge(df_met, df_cluster[['Station_Code', 'Cluster_ID']], on='Station_Code', how='inner')
    df_merged['Cluster Label'] = df_merged['Cluster_ID'].apply(lambda x: f"Cluster {int(x)}")
    
    return df_merged

# --- [新增功能] 計算並打印趨勢統計量 ---
def calculate_and_print_trends(df):
    """
    計算每個 Buffer 和 Cluster 下 UR/PD 的 Mann-Kendall 趨勢
    並打印 Slope (變化速率) 和 P-value (顯著性)
    """
    buffers = sorted(df['Buffer_km'].unique())
    clusters = sorted(df['Cluster_ID'].unique())
    metrics = ['UR', 'PD']
    
    results = []

    print("\n" + "="*85)
    print(f"{'Buffer':<10} | {'Cluster':<12} | {'Metric':<6} | {'Sen\'s Slope':<12} | {'P-Value':<10} | {'Trend Sig'}")
    print("-" * 85)

    for b in buffers:
        for c in clusters:
            # 篩選特定 Buffer 和 Cluster 的數據
            subset = df[(df['Buffer_km'] == b) & (df['Cluster_ID'] == c)]
            
            # 按年份聚合（取該 Cluster 內所有站點的平均值作為該年的代表值）
            # 這樣可以消除個別站點波動，看整體區域趨勢
            yearly_series = subset.groupby('Year')[metrics].mean().sort_index()
            
            if len(yearly_series) < 5:
                continue

            for m in metrics:
                try:
                    # 執行 Mann-Kendall 測試
                    data = yearly_series[m]
                    res = mk.original_test(data)
                    
                    slope = res.slope
                    p_val = res.p
                    
                    # 判斷顯著性星號
                    if p_val < 0.001: sig = "*** (High)"
                    elif p_val < 0.01: sig = "** (Med)"
                    elif p_val < 0.05: sig = "* (Low)"
                    else: sig = "ns"
                    
                    print(f"{b} km      | Cluster {int(c)}    | {m:<6} | {slope:>12.4f} | {p_val:>10.4f} | {sig}")
                    
                    results.append({
                        'Buffer_km': b,
                        'Cluster': c,
                        'Metric': m,
                        'Slope': slope,
                        'P_Value': p_val,
                        'Significant': sig
                    })
                except Exception as e:
                    print(f"Error calc trend for B{b}-C{c}-{m}: {e}")

    print("="*85 + "\n")
    print("註: Slope > 0 代表增長，Slope < 0 代表減少。")
    print("    Sig: *** p<0.001, ** p<0.01, * p<0.05, ns = Not Significant\n")
    
    return pd.DataFrame(results)

def plot_3x2_grid(df):
    """生成 3x2 排列的組合圖 (行: 1,3,5km; 列: UR, PD)"""
    if df.empty: return

    buffers = sorted(df['Buffer_km'].unique())
    n_rows = len(buffers)
    n_cols = 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows), sharex=True)
    
    custom_palette = {
        "Cluster 1": "#D62728", 
        "Cluster 2": "#1F77B4", 
        "Cluster 3": "#2CA02C"
    }

    print("Generating plots...")

    for i, b_km in enumerate(buffers):
        sub_df = df[df['Buffer_km'] == b_km]
        if sub_df.empty: continue

        # --- UR Plot ---
        ax_ur = axes[i, 0]
        sns.lineplot(
            data=sub_df, x='Year', y='UR', hue='Cluster Label', 
            palette=custom_palette, style='Cluster Label', 
            markers=True, dashes=False, linewidth=2.5, ax=ax_ur, errorbar=None
        )
        ax_ur.set_title(f"Urban Ratio (UR) - {b_km}km Buffer", fontsize=16, fontweight='bold')
        ax_ur.set_ylabel("Urban Ratio (%)", fontsize=12, fontweight='bold')
        ax_ur.grid(axis='y', linestyle='--', alpha=0.5)
        
        if i == 0:
            ax_ur.legend(title=None, fontsize=10, loc='upper left')
        else:
            if ax_ur.get_legend(): ax_ur.get_legend().remove()

        # --- PD Plot ---
        ax_pd = axes[i, 1]
        sns.lineplot(
            data=sub_df, x='Year', y='PD', hue='Cluster Label', 
            palette=custom_palette, style='Cluster Label', 
            markers=True, dashes=False, linewidth=2.5, ax=ax_pd, errorbar=None
        )
        ax_pd.set_title(f"Patch Density (PD) - {b_km}km Buffer", fontsize=16, fontweight='bold')
        ax_pd.set_ylabel("Patch Density (No./ha)", fontsize=12, fontweight='bold')
        ax_pd.grid(axis='y', linestyle='--', alpha=0.5)
        
        if i == 0:
            ax_pd.legend(title=None, fontsize=10, loc='upper right')
        else:
            if ax_pd.get_legend(): ax_pd.get_legend().remove()
            
        if i == n_rows - 1:
            ax_ur.set_xlabel("Year", fontsize=12, fontweight='bold')
            ax_pd.set_xlabel("Year", fontsize=12, fontweight='bold')
        else:
            ax_ur.set_xlabel("")
            ax_pd.set_xlabel("")

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_PLOT_DIR, "Urbanization_Trends.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[Success] Plot saved to: {save_path}")
    plt.show()

# --- 主程序 ---
if __name__ == "__main__":
    df_all = load_all_data()
    
    if not df_all.empty:
        # 1. 先計算並打印統計數據
        stats_df = calculate_and_print_trends(df_all)
        
        # 2. 再繪圖
        plot_3x2_grid(df_all)
        
        # 可選：保存統計結果到 CSV
        stats_csv_path = os.path.join(OUTPUT_PLOT_DIR, "Urban_Trend_Statistics.csv")
        stats_df.to_csv(stats_csv_path, index=False)
        print(f"[Success] Trend statistics saved to: {stats_csv_path}")