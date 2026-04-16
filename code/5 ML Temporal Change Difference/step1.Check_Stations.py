import os
import pandas as pd

# --- 0. 設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
PRECIP_DIR = os.path.join(BASE_DIR, "Precipitation")
WEATHER_FILE = os.path.join(PRECIP_DIR, "Station_Climate_Variables_Annual_Cleaned.csv")
LAND_FILE = os.path.join(BASE_DIR, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
TERRAIN_FILE = os.path.join(BASE_DIR, "Terrain_HK", "Terrain_Statistics_Output_v3.csv")
CLUSTER_DIR = os.path.join(BASE_DIR, "Precipitation", "Regional_Classification", "Period_Comparison")
OVERALL_CLUSTER_FILE = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Regional_Classification\station_clusters.csv"

FIXED_BUFFER_KM = 5

# --- 1. 輔助函數 ---
def standardize_col(df):
    if df.empty: return df
    df.columns = df.columns.str.strip()
    if 'Station_Code' in df.columns: return df
    variations = ['Station_Co', 'Station_C', 'Station', 'Stn_Code', 'Code', 'ID', 'Station_ID', 'Stn']
    for v in variations:
        match = next((c for c in df.columns if c.upper() == v.upper()), None)
        if match:
            df.rename(columns={match: 'Station_Code'}, inplace=True)
            return df
    return df

def get_cluster_mapping(period_name):
    if period_name == "Overall": path = OVERALL_CLUSTER_FILE
    elif period_name == "Period 1": path = os.path.join(CLUSTER_DIR, "Cluster_Period1_1985_2005.csv")
    else: path = os.path.join(CLUSTER_DIR, "Cluster_Period2_2005_2025.csv")
    
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = standardize_col(df)
        if 'Cluster' in df.columns: df.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
        return df[['Station_Code', 'Cluster_ID']]
    return pd.DataFrame()

def load_merged_data(target_idx, period_start, period_end):
    # 1. 降雨
    idx_folder = os.path.join(PRECIP_DIR, target_idx)
    if not os.path.exists(idx_folder): return pd.DataFrame()
    
    precip_list = []
    for f in os.listdir(idx_folder):
        if not f.endswith(".csv") or "merged" in f: continue
        parts = f.split('_')
        if f.startswith("rf_") and len(parts)>=2: code = parts[1]
        elif f.startswith("rfhourly"): code = f.replace("rfhourly","").replace(".csv","")
        else: continue
        
        try:
            df = pd.read_csv(os.path.join(idx_folder, f))
            df['Station_Code'] = code
            if 'Year' in df.columns and target_idx in df.columns:
                df_p = df[(df['Year'] >= period_start) & (df['Year'] <= period_end)]
                precip_list.append(df_p[['Station_Code', 'Year']])
        except: pass
        
    if not precip_list: return pd.DataFrame()
    df_master = pd.concat(precip_list)
    
    # 2. Merge Environment (模擬真實分析時的交集過濾)
    for fpath, ftype in [(WEATHER_FILE, "Weather"), (LAND_FILE, "Land"), (TERRAIN_FILE, "Terrain")]:
        if os.path.exists(fpath):
            df_env = pd.read_csv(fpath)
            df_env = standardize_col(df_env)
            if 'Station_Code' not in df_env.columns: continue
            
            if ftype == "Land" and 'Buffer_km' in df_env.columns:
                df_env = df_env[df_env['Buffer_km'] == FIXED_BUFFER_KM]
            
            keys = ['Station_Code', 'Year'] if 'Year' in df_env.columns else ['Station_Code']
            # 只取鍵值進行 merge 測試，不需具體數據
            df_env = df_env[keys].drop_duplicates()
            
            df_master = pd.merge(df_master, df_env, on=keys, how='inner')
            
    return df_master

# --- 2. 主執行 ---
if __name__ == "__main__":
    SCENARIOS = [
        ("Overall", 1985, 2025),
        ("Period 1", 1985, 2005),
        ("Period 2", 2005, 2025)
    ]
    TARGETS = ["PI", "Pmx", "P5days", "P95", "P99", "Days50", "Days25", "CRD", "DatPmx"]
    
    print(f"{'Scenario':<10} | {'Target':<8} | {'Reg 1 Count':<12} | {'Reg 2 Count':<12} | {'Reg 3 Count':<12} | {'Status'}")
    print("-" * 80)
    
    for sc_name, start, end in SCENARIOS:
        df_cluster = get_cluster_mapping(sc_name)
        if df_cluster.empty:
            print(f"{sc_name:<10} | {'ALL':<8} | {'Cluster File Missing':<40}")
            continue
            
        for idx in TARGETS:
            # 讀取合併後的數據 (Precip + Weather + Land + Terrain)
            df_data = load_merged_data(idx, start, end)
            
            if df_data.empty:
                print(f"{sc_name:<10} | {idx:<8} | {'0':<12} | {'0':<12} | {'0':<12} | No Data")
                continue
                
            # 關聯 Cluster
            df_final = pd.merge(df_data, df_cluster, on='Station_Code', how='inner')
            
            # 統計各 Region 數量
            counts = df_final['Cluster_ID'].value_counts()
            c1 = counts.get(1, 0)
            c2 = counts.get(2, 0)
            c3 = counts.get(3, 0)
            
            # 檢查是否滿足閾值
            status_r1 = "OK" if c1 >= 20 else "DROP (<20)"
            status_r2 = "OK" if c2 >= 20 else "DROP (<20)"
            status_r3 = "OK" if c3 >= 20 else "DROP (<20)"
            
            # 簡單顯示狀態，如果有任一 Region 被 DROP 則標記
            status_summary = "All OK"
            if c1 < 20 or c2 < 20 or c3 < 20:
                status_summary = "⚠️ Some Drops"
                
            print(f"{sc_name:<10} | {idx:<8} | {c1:<12} | {c2:<12} | {c3:<12} | {status_summary}")
            if c1 < 20 and c1 > 0: print(f"    -> Note: Region 1 has only {c1} records. Threshold is 20.")