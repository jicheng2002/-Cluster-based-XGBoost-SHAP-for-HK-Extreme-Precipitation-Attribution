import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# --- 0. 全局設置 (Settings) ---
plt.rcParams['font.sans-serif'] = ['Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("ticks")

# 設定路徑 (請根據您的實際環境修改)
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
precip_dir = os.path.join(base_dir, "Precipitation")
weather_root_dir = os.path.join(base_dir, "HKO_Official_Met_Data")
landscape_file = os.path.join(base_dir, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
terrain_file = os.path.join(base_dir, "Terrain_HK", "Terrain_Statistics_Output_v3.csv")

# [新增] 聚類標籤文件路徑
cluster_map_path = os.path.join(base_dir, "Station_Cluster_Map.csv")

# 輸出路徑
output_dir = os.path.join(base_dir, "Analysis_Result", "Cluster_Attribution")
plot_dir = os.path.join(output_dir, "Plots")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

FIXED_BUFFER_KM = 3
STATION_NAME_MAP = {} # 用於標準化站點名稱

# --- 1. 數據處理函數 (Data Processing) ---

def process_daily_weather_data(root_path):
    """讀取並聚合每日氣象數據至年尺度"""
    if not os.path.exists(root_path):
        print(f"[Error] Weather path not found: {root_path}")
        return pd.DataFrame()

    print(" -> Processing Weather Data...")
    var_mapping = {'Humidity': 'RH_mean', 'Temperature': 'T_mean', 
                   'Wind': 'Wind_mean', 'Pressure': 'Pressure_mean'}
    all_annual_data = []

    for root, dirs, files in os.walk(root_path):
        for file in files:
            if not file.endswith(".csv") or "Daily_Clean" not in file: continue
            parts = file.split('_')
            if len(parts) < 2: continue
            
            station_code = parts[0].upper()
            STATION_NAME_MAP[parts[1].upper()] = station_code # Map name to code
            
            current_var = next((v for k, v in var_mapping.items() if k.upper() in file.upper()), None)
            if current_var is None: continue

            try:
                df = pd.read_csv(os.path.join(root, file))
                df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
                df['Year'] = pd.to_numeric(df['Year'], errors='coerce').dropna().astype(int)
                df_annual = df.groupby('Year')['Value'].mean().reset_index()
                df_annual['Station_Code'] = station_code
                df_annual['Var_Type'] = current_var
                all_annual_data.append(df_annual)
            except: pass

    if not all_annual_data: return pd.DataFrame()
    big_df = pd.concat(all_annual_data, ignore_index=True)
    return big_df.pivot_table(index=['Station_Code', 'Year'], columns='Var_Type', values='Value').reset_index()

def load_and_merge_data(target_index_name):
    """加載並合併所有數據源：降水 + 氣象 + 城市 + 地形 + [聚類]"""
    # A. 降水指標
    index_folder = os.path.join(precip_dir, "Pre_Index", target_index_name)
    if not os.path.exists(index_folder): return pd.DataFrame()
    
    precip_list = []
    for f in os.listdir(index_folder):
        if f.endswith(".csv") and f.startswith("rf_") and "merged" not in f:
            raw_id = f.split('_')[1]
            sid = STATION_NAME_MAP.get(raw_id.upper(), raw_id.upper())
            try:
                df = pd.read_csv(os.path.join(index_folder, f))
                if target_index_name in df.columns and 'Year' in df.columns:
                    df['Year'] = pd.to_numeric(df['Year'], errors='coerce').dropna().astype(int)
                    df['Station_Code'] = sid
                    precip_list.append(df[['Station_Code', 'Year', target_index_name]])
            except: pass
            
    if not precip_list: return pd.DataFrame()
    df_precip = pd.concat(precip_list).rename(columns={target_index_name: 'Target_Y'})

    # B. 氣象數據 (使用緩存)
    global cached_weather
    if 'cached_weather' not in globals(): cached_weather = process_daily_weather_data(weather_root_dir)
    if cached_weather.empty: return pd.DataFrame()

    # C. 城市景觀 (UR, PD)
    if os.path.exists(landscape_file):
        df_land = pd.read_csv(landscape_file)
        if 'Buffer_km' in df_land.columns: df_land = df_land[df_land['Buffer_km'] == FIXED_BUFFER_KM]
        
        # 僅保留 PD 和 UR
        metrics = ['PD', 'UR']
        cols_to_keep = ['Station_Code', 'Year'] + [m for m in metrics if m in df_land.columns]
        df_land = df_land[cols_to_keep].copy()
        
        # 標準化站點名稱
        df_land['Station_Code'] = df_land['Station_Code'].astype(str).str.upper().apply(lambda x: STATION_NAME_MAP.get(x, x))
        df_land.columns = [f"{c}_{FIXED_BUFFER_KM}km" if c in metrics else c for c in df_land.columns]
    else: df_land = pd.DataFrame()

    # D. 地形數據 (Elev, Slope, Roughness)
    if os.path.exists(terrain_file):
        df_terrain = pd.read_csv(terrain_file)
        # 嘗試標準化列名
        col_map = {c: c.strip() for c in df_terrain.columns}
        df_terrain.rename(columns=col_map, inplace=True)
        id_col = next((c for c in df_terrain.columns if c.lower() in ['station_code', 'station', 'id']), None)
        
        if id_col:
            df_terrain.rename(columns={id_col: 'Station_Code'}, inplace=True)
            df_terrain['Station_Code'] = df_terrain['Station_Code'].astype(str).str.upper().apply(lambda x: STATION_NAME_MAP.get(x, x))
            
            # 篩選特定列：Elev_Mean, Slope_Mean, Roughness (Elev_std)
            search_str = f"{FIXED_BUFFER_KM}km"
            valid_cols = []
            for c in df_terrain.columns:
                if search_str in c:
                    lower_c = c.lower()
                    if 'elev' in lower_c and 'std' in lower_c: valid_cols.append(c) # Roughness
                    elif 'elev' in lower_c and 'mean' in lower_c: valid_cols.append(c) # Elevation
                    elif 'slope' in lower_c and 'mean' in lower_c: valid_cols.append(c) # Slope
            
            df_terrain = df_terrain[['Station_Code'] + valid_cols]
        else: df_terrain = pd.DataFrame()
    else: df_terrain = pd.DataFrame()

    # E. 合併聚類標籤 (關鍵步驟)
    if os.path.exists(cluster_map_path):
        df_cluster = pd.read_csv(cluster_map_path)
        # 假設文件有 Station_Code 和 Cluster_ID 兩列
        df_cluster.columns = [c.strip() for c in df_cluster.columns]
        df_cluster['Station_Code'] = df_cluster['Station_Code'].astype(str).str.upper().apply(lambda x: STATION_NAME_MAP.get(x, x))
        
        # 合併所有數據
        try:
            df_m = pd.merge(df_precip, cached_weather, on=['Station_Code', 'Year'], how='inner')
            if not df_land.empty: df_m = pd.merge(df_m, df_land, on=['Station_Code', 'Year'], how='inner')
            if not df_terrain.empty: df_m = pd.merge(df_m, df_terrain, on='Station_Code', how='inner')
            df_m = pd.merge(df_m, df_cluster, on='Station_Code', how='inner') # Inner join 確保只有被聚類的站點參與
            return df_m.dropna()
        except Exception as e:
            print(f"Merge Error: {e}")
            return pd.DataFrame()
    else:
        print("[Warning] Station_Cluster_Map.csv not found! Please create it.")
        return pd.DataFrame()

# --- 2. 核心分析函數 (XGBoost + SHAP per Cluster) ---

def run_cluster_specific_analysis(df, target_name):
    """
    對每個聚類分別訓練模型並計算 SHAP 值
    """
    clusters = sorted(df['Cluster_ID'].unique())
    results_list = []
    shap_plot_data = {} # 用於存儲畫圖數據
    
    # 排除非特徵列
    exclude_cols = ['Station_Code', 'Year', 'Target_Y', 'Buffer_km', 'Cluster_ID']
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    print(f"  Features used ({len(feature_cols)}): {feature_cols}")

    for cluster in clusters:
        print(f"    -> Analyzing Cluster: {cluster} ...")
        
        # 1. 篩選數據
        df_c = df[df['Cluster_ID'] == cluster].copy()
        
        if len(df_c) < 30: # 數據過少保護
            print(f"       [Skip] Not enough data (N={len(df_c)})")
            continue
            
        X = df_c[feature_cols]
        y = df_c['Target_Y']
        
        # 2. 訓練模型
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=42, objective='reg:squarederror'
        )
        model.fit(X_train, y_train)
        
        # 3. 評估
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # 4. SHAP 計算
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X) # 計算全量數據的SHAP以便統計
        
        # 保存畫圖數據
        shap_plot_data[cluster] = {
            'shap_values': shap_values,
            'X': X,
            'r2': r2,
            'n': len(df_c)
        }
        
        # 5. 計算特徵重要性 (Mean |SHAP|)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        
        temp_df = pd.DataFrame({
            'Target': target_name,
            'Cluster': cluster,
            'Feature': feature_cols,
            'Mean_Abs_SHAP': mean_abs_shap,
            'R2': r2,
            'RMSE': rmse
        })
        results_list.append(temp_df)
        
    summary_df = pd.concat(results_list, ignore_index=True) if results_list else pd.DataFrame()
    return summary_df, shap_plot_data

# --- 3. 可視化函數 (Comparative Plotting) ---

def plot_comparative_shap(shap_data, target_name):
    """
    生成並排的 SHAP Summary Bar Plot
    """
    clusters = sorted(shap_data.keys())
    n = len(clusters)
    if n == 0: return

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 7), sharey=False)
    if n == 1: axes = [axes] # Handle single cluster case
    
    plt.suptitle(f"Cluster-Specific Drivers for {target_name}", fontsize=18, fontweight='bold', y=1.05)
    
    for i, cluster in enumerate(clusters):
        ax = axes[i]
        data = shap_data[cluster]
        
        # 使用 SHAP 內置繪圖，但在我們自定義的軸上
        plt.sca(ax) 
        plt.title(f"{cluster}\n($R^2$={data['r2']:.2f}, N={data['n']})", fontsize=14, fontweight='bold', color='#333333')
        
        # Bar plot 顯示特徵重要性排名
        shap.summary_plot(
            data['shap_values'], data['X'], plot_type="bar",
            show=False, max_display=10, color='#2A8B88'
        )
        
        ax.set_xlabel("mean(|SHAP value|)", fontsize=10)
        
        # 只在第一張圖顯示 Y 軸標籤，其他的隱藏以節省空間
        if i > 0:
            ax.set_ylabel("")
            ax.set_yticklabels([])
            
    plt.tight_layout()
    save_path = os.path.join(plot_dir, f"SHAP_Compare_{target_name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    -> Plot saved: {save_path}")

# --- 4. 主程序 (Main Execution) ---

if __name__ == "__main__":
    # 定義您想要分析的指標
    targets = ["Pmx", "Days50", "P99", "CRD"] 
    
    # 檢查聚類文件
    if not os.path.exists(cluster_map_path):
        print(f"[STOP] Please create '{cluster_map_path}' first!")
        print("Format: Station_Code, Cluster_ID (e.g., HKO, Region 1)")
        exit()

    # 初始化緩存
    cached_weather = process_daily_weather_data(weather_root_dir)
    
    all_results = []
    
    print("\n=== Starting Cluster-Specific Attribution Analysis ===\n")
    
    for idx in targets:
        print(f"Processing Target: {idx}")
        
        # 1. 加載數據
        df_master = load_and_merge_data(idx)
        
        if df_master.empty:
            print(f"  [Skip] No data found for {idx}")
            continue
            
        if 'Cluster_ID' not in df_master.columns:
            print("  [Skip] Cluster_ID not found in merged data.")
            continue
            
        # 2. 運行分析
        res_summary, shap_data = run_cluster_specific_analysis(df_master, idx)
        
        if not res_summary.empty:
            all_results.append(res_summary)
            
            # 3. 畫圖
            plot_comparative_shap(shap_data, idx)
        else:
            print("  [Info] Analysis yielded no results (possibly low data).")
            
        print("-" * 30)

    # 4. 保存匯總結果
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        summary_path = os.path.join(output_dir, "Full_Cluster_Attribution_Table.csv")
        final_df.to_csv(summary_path, index=False)
        print(f"\n=== Analysis Complete. Summary saved to: {summary_path} ===")
    else:
        print("\n=== Analysis Complete. No results generated. ===")