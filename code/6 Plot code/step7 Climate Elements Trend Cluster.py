import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pymannkendall as mk  # 請確保已安裝: pip install pymannkendall

# --- 0. 全局設置 ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.unicode_minus': False,
    'font.size': 14
})
sns.set_style("ticks")

BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
HKO_DATA_DIR = os.path.join(BASE_DIR, "HKO_Official_Met_Data")
OUTPUT_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Plots", "Meteorological_Trends_Cluster")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 聚類文件路徑
ANALYSIS_CONFIGS = {
    "Full_40_Years": {
        "range": (1985, 2025),
        "cluster_file": os.path.join(BASE_DIR, r"Analysis_Result\Regional_Classification\station_clusters.csv")
    },
    "Period_1_Early": {
        "range": (1985, 2004),
        "cluster_file": os.path.join(BASE_DIR, r"Analysis_Result\Regional_Classification\Period_Comparison\Cluster_Period1_1985_2004.csv")
    },
    "Period_2_Late": {
        "range": (2005, 2025),
        "cluster_file": os.path.join(BASE_DIR, r"Analysis_Result\Regional_Classification\Period_Comparison\Cluster_Period2_2005_2025.csv")
    }
}

MET_VARS = {'Temperature': 'Temp (°C)', 'Wind': 'Wind (m/s)', 'Humidity': 'RH (%)', 'Pressure': 'MSLP (hPa)'}
CLUSTER_PALETTE = {1: '#D62728', 2: '#1F77B4', 3: '#2CA02C'}

# --- 1. 數據處理函數 ---

def calculate_cluster_trends(df, config_name):
    """計算每個 Cluster 的趨勢統計量 (Mann-Kendall)"""
    stats_list = []
    
    for var in MET_VARS.keys():
        if var not in df.columns: continue
        
        # 按 Cluster 分組，計算該集群的年度平均序列
        cluster_means = df.groupby(['Cluster_ID', 'Year'])[var].mean().reset_index()
        
        for cid in sorted(cluster_means['Cluster_ID'].unique()):
            series = cluster_means[cluster_means['Cluster_ID'] == cid].sort_values('Year')[var]
            
            if len(series) < 5: continue
            
            # 執行 Mann-Kendall 檢驗
            res = mk.original_test(series)
            
            stats_list.append({
                'Period': config_name,
                'Variable': var,
                'Cluster': f"Cluster {cid}",
                'Trend_Type': res.trend,           # increasing, decreasing, or no trend
                'Sen_Slope': round(res.slope, 4),  # 每年的變化速率
                'P_Value': round(res.p, 4),        # 顯著性
                'Significant': "Yes" if res.p < 0.05 else "No"
            })
            
    return stats_list

def load_met_data(start_yr, end_yr):
    all_records = []
    for var_folder in MET_VARS.keys():
        path = os.path.join(HKO_DATA_DIR, var_folder)
        if not os.path.exists(path): continue
        files = [f for f in os.listdir(path) if "Daily_Clean" in f]
        for f in files:
            stn = f.split('_')[0]
            try:
                df = pd.read_csv(os.path.join(path, f))
                df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
                df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
                df = df[(df['Year'] >= start_yr) & (df['Year'] <= end_yr)].dropna()
                if df.empty: continue
                ann = df.groupby('Year')['Value'].mean().reset_index()
                ann['Station_Code'] = stn
                ann['Variable'] = var_folder
                all_records.append(ann)
            except: continue
    if not all_records: return pd.DataFrame()
    return pd.concat(all_records).pivot_table(index=['Station_Code', 'Year'], columns='Variable', values='Value').reset_index()

# --- 2. 主執行程序 ---

if __name__ == "__main__":
    all_period_stats = []

    for name, config in ANALYSIS_CONFIGS.items():
        print(f"\n>>> Analyzing {name}...")
        s_yr, e_yr = config['range']
        
        df_met = load_met_data(s_yr, e_yr)
        
        if os.path.exists(config['cluster_file']):
            df_c = pd.read_csv(config['cluster_file'])
            df_c.columns = [c.strip() for c in df_c.columns]
            stn_col = next((c for c in df_c.columns if c.lower() in ['station_code', 'station_co', 'station', 'code']), None)
            cls_col = next((c for c in df_c.columns if 'cluster' in c.lower()), None)
            
            if stn_col and cls_col:
                df_c = df_c[[stn_col, cls_col]].rename(columns={stn_col: 'Station_Code', cls_col: 'Cluster_ID'})
                df_c['Station_Code'] = df_c['Station_Code'].astype(str).str.strip()
                df_c['Cluster_ID'] = pd.to_numeric(df_c['Cluster_ID'], errors='coerce').astype(int)
                
                df_final = pd.merge(df_met, df_c, on='Station_Code', how='inner')
                
                if not df_final.empty:
                    # 1. 計算並存儲趨勢統計
                    period_stats = calculate_cluster_trends(df_final, name)
                    all_period_stats.extend(period_stats)
                    
                    # 2. 打印趨勢結果到控制台
                    print(f"--- Trend Results for {name} ---")
                    temp_df = pd.DataFrame(period_stats)
                    print(temp_df[['Variable', 'Cluster', 'Sen_Slope', 'P_Value', 'Significant']])
                    
                    # 3. 繪圖 (沿用之前的繪圖邏輯)
                    # 此處略過繪圖代碼以簡化展示，實際運行時可加上之前的 plot_period_trends 函數
                else:
                    print("No matching data.")

    # 保存所有統計結果到 CSV
    if all_period_stats:
        summary_df = pd.DataFrame(all_period_stats)
        summary_path = os.path.join(OUTPUT_DIR, "Meteorological_Trend_Statistics.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[Success] All trend statistics saved to: {summary_path}")