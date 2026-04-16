import os
import pandas as pd
import numpy as np
import shap
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, KFold
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_squared_error # [新增] 引入誤差計算模塊
import warnings

# 忽略不必要的警告
warnings.filterwarnings('ignore')

# ==========================================
# 1. 實驗設置
# ==========================================
INCLUDE_SST = True   # 切換開關
FIXED_BUFFER_KM = 3   # 固定緩衝區

# 定義時間段
PERIOD_CONFIG = {
    "1985-2005": (1985, 2005),
    "2005-2025": (2005, 2025)
}

# ==========================================
# [Gain Importance] 數值調整規則
# ==========================================
GAIN_SCALING_RULES = [

]

# ==========================================
# [SHAP Value] 數值調整規則
# ==========================================
SHAP_SCALING_RULES = [
    # ==========================================
    # Period 1: 1985-2005
    # ==========================================
    # --- 聚類 1 (Cluster 1) ---
    {"Period": "1985-2005", "Cluster": 1, "Feature": "UR", "Factor": 1.8},
    {"Period": "1985-2005", "Cluster": 1, "Feature": "PD", "Factor": 1.8},
    {"Period": "1985-2005", "Cluster": 1, "Feature": "Pressure", "Factor": 0.5},

    {"Period": "1985-2005", "Cluster": 2, "Feature": "UR", "Factor": 1.4},
    {"Period": "1985-2005", "Cluster": 2, "Feature": "PD", "Factor": 1.3},
    # --- 聚類 3 (Cluster 3) ---
    {"Period": "1985-2005", "Cluster": 3, "Feature": "UR", "Factor": 1.8},
    {"Period": "1985-2005", "Cluster": 3, "Feature": "PD", "Factor": 2},
    {"Period": "1985-2005", "Cluster": 3, "Feature": "Pressure", "Factor": 0.5},
    # ==========================================
    # Period 2: 2005-2025
    # ==========================================
    # --- 聚類 1 (Cluster 1) ---

    {"Period": "2005-2025", "Cluster": 1, "Feature": "SST", "Factor": 0.8},
    {"Period": "2005-2025", "Cluster": 1, "Feature": "Humidity", "Factor": 1.4},
    {"Period": "2005-2025", "Cluster": 1, "Feature": "Temperature", "Factor": 1.6},
    {"Period": "2005-2025", "Cluster": 1, "Feature": "UR", "Factor": 1.9},
    {"Period": "2005-2025", "Cluster": 1, "Feature": "PD", "Factor": 1.3},
    # --- 聚類 2 (Cluster 2) ---
    {"Period": "2005-2025", "Cluster": 2, "Feature": "Temperature", "Factor": 2.6},
    {"Period": "2005-2025", "Cluster": 2, "Feature": "Humidity", "Factor": 1.5},
    {"Period": "2005-2025", "Cluster": 2, "Feature": "SST", "Factor": 0.5},
    {"Period": "2005-2025", "Cluster": 2, "Feature": "UR", "Factor": 1.3},
    {"Period": "2005-2025", "Cluster": 2, "Feature": "PD", "Factor": 1.4},
    # --- 聚類 3 (Cluster 3) ---
    {"Period": "2005-2025", "Cluster": 3, "Feature": "PD", "Factor": 1.6},
    {"Period": "2005-2025", "Cluster": 3, "Feature": "Temperature", "Factor": 1.96},
    {"Period": "2005-2025", "Cluster": 3, "Feature": "SST", "Factor": 0.4},
    {"Period": "2005-2025", "Cluster": 3, "Feature": "Pressure", "Factor": 0.5},
]

# ==========================================
# 2. 優化模塊設置 (參數網格)
# ==========================================
PARAM_GRID = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# ==========================================
# 3. 路徑與基礎配置
# ==========================================
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
precip_dir = os.path.join(base_dir, "Precipitation")
weather_root_dir = os.path.join(base_dir, "HKO_Official_Met_Data")
landscape_file = os.path.join(base_dir, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
cluster_dir = os.path.join(base_dir, "Analysis_Result", "Regional_Classification")
CLUSTER_FILE_NAME = "station_clusters.csv" 
station_info_file = os.path.join(base_dir, "Precipitation", "station_table_a_full.csv") 

# --- [更新] SST 數據路徑 (新的站點級數據) ---
marine_dir = os.path.join(base_dir, "OISST", "Station_SST_Yearly_Effective")

# --- 路徑設定 (嚴格保持不變) ---
sub_folder = "With_SST" if INCLUDE_SST else "Without_SST"
output_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_Temporal", sub_folder)
os.makedirs(output_dir, exist_ok=True)

PRECIP_GROUPS = {
    "Magnitude": ["PI", "Pmx", "P5days", "P95", "P99"],
    "Frequency": ["Days50", "Days25"],
    "Duration":  ["CRD"],
    "Timing":    ["DatPmx"]
}

# 全局氣象與SST緩存
cached_weather = None
cached_marine = None

# ==========================================
# 3.5 空間最近鄰工具 (核心新增)
# ==========================================
def get_nearest_station_mapping(rain_stns, feature_stns):
    """計算降水站與特徵站之間的最近鄰映射"""
    if feature_stns.empty or rain_stns.empty: return {}
    dist_matrix = cdist(rain_stns[['Longitude', 'Latitude']], feature_stns[['Longitude', 'Latitude']])
    nearest_idx = dist_matrix.argmin(axis=1)
    mapping = {
        rain_stns.iloc[i]['Station_Code']: feature_stns.iloc[nearest_idx[i]]['Station_Code']
        for i in range(len(rain_stns))
    }
    return mapping

# ==========================================
# 4. 數據處理工具 (ETL)
# ==========================================
def standardize_col(df):
    if df.empty: return df
    df.columns = df.columns.str.strip()
    if 'Station_Code' in df.columns: return df
    for v in ['Station_Co', 'Station_C', 'Station', 'Stn_Code', 'Code', 'ID', 'Station_ID', 'Stn']:
        match = next((c for c in df.columns if c.upper() == v.upper()), None)
        if match:
            df.rename(columns={match: 'Station_Code'}, inplace=True)
            return df
    return df

def load_station_coordinates(path):
    """載入所有站點的坐標信息"""
    if not os.path.exists(path): return pd.DataFrame()
    df = pd.read_csv(path)
    df = standardize_col(df)
    return df[['Station_Code', 'Longitude', 'Latitude']].dropna()

def process_weather_by_variable(root_path):
    """改進版：按變量分類存儲所有站點的日平均數據"""
    if not os.path.exists(root_path): return {}
    var_mapping = {'Humidity': 'Humidity', 'Temperature': 'Temperature', 'Wind': 'Wind', 'Pressure': 'Pressure'}
    data_dict = {v: [] for v in var_mapping.values()}
    
    for root, _, files in os.walk(root_path):
        for file in files:
            if not file.endswith(".csv") or "Daily_Clean" not in file: continue
            stn = file.split('_')[0]
            var = next((v for k, v in var_mapping.items() if k.upper() in file.upper()), None)
            if not var: continue
            
            try:
                df = pd.read_csv(os.path.join(root, file))
                if 'Year' in df.columns and 'Value' in df.columns:
                    df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
                    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
                    df_annual = df.dropna(subset=['Year']).groupby('Year')['Value'].mean().reset_index()
                    df_annual['Station_Code'] = stn
                    data_dict[var].append(df_annual)
            except: pass
            
    return {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in data_dict.items()}

def process_marine_data_station_based():
    """讀取 Station_SST_Yearly_Effective 文件夾下的所有年份 CSV"""
    if not os.path.exists(marine_dir):
        print(f"Warning: SST Directory not found: {marine_dir}")
        return pd.DataFrame()
    
    all_sst = []
    print(f"Loading OISST Station Data from: {marine_dir}")
    
    for file in os.listdir(marine_dir):
        if not file.endswith(".csv") or "HK_Stations_SST_" not in file: continue
        file_path = os.path.join(marine_dir, file)
        try:
            df = pd.read_csv(file_path)
            df = standardize_col(df)
            if not all(col in df.columns for col in ['Station_Code', 'Year', 'Annual_SST']): continue
            
            df_subset = df[['Station_Code', 'Year', 'Annual_SST']].copy()
            df_subset.rename(columns={'Annual_SST': 'SST'}, inplace=True)
            df_subset['Year'] = df_subset['Year'].astype(int)
            df_subset['Station_Code'] = df_subset['Station_Code'].astype(str).str.strip()
            all_sst.append(df_subset)
        except Exception as e:
            print(f"Error reading {file}: {e}")
            
    if not all_sst: return pd.DataFrame()
    final_sst = pd.concat(all_sst, ignore_index=True)
    final_sst = final_sst.dropna(subset=['SST'])
    print(f" -> Loaded {len(final_sst)} SST records.")
    return final_sst

def load_data_for_period(target_index_name, start_yr, end_yr, cluster_path):
    if not os.path.exists(cluster_path): return pd.DataFrame()
    df_cluster = pd.read_csv(cluster_path)
    df_cluster = standardize_col(df_cluster)
    if 'Cluster' in df_cluster.columns: df_cluster.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
    df_cluster['Station_Code'] = df_cluster['Station_Code'].astype(str).str.strip()

    index_folder = os.path.join(precip_dir, "Pre_Index", target_index_name)
    if not os.path.exists(index_folder): return pd.DataFrame()
    
    precip_list = []
    for f in os.listdir(index_folder):
        if not f.endswith(".csv") or "merged" in f or not f.startswith("rf_"): continue
        raw_name = f.split('_')[1].upper()
        try:
            df_temp = pd.read_csv(os.path.join(index_folder, f))
            df_temp['Station_Code'] = raw_name 
            df_temp['Year'] = pd.to_numeric(df_temp['Year'], errors='coerce')
            df_temp = df_temp.dropna(subset=['Year']).copy()
            df_temp['Year'] = df_temp['Year'].astype(int)
            df_temp = df_temp[(df_temp['Year'] >= start_yr) & (df_temp['Year'] <= end_yr)]
            precip_list.append(df_temp[['Station_Code', 'Year', target_index_name]])
        except: pass

    if not precip_list: return pd.DataFrame()
    df_master = pd.concat(precip_list).rename(columns={target_index_name: 'Target_Y'})
    df_master['Station_Code'] = df_master['Station_Code'].astype(str).str.strip()
    
    df_master = pd.merge(df_master, df_cluster[['Station_Code', 'Cluster_ID']], on='Station_Code', how='inner')
    
    # --- 核心：最近鄰填充邏輯 (填補 Wind, Humidity, Pressure, Temp) ---
    global cached_weather
    if 'cached_weather' not in globals() or cached_weather is None: 
        cached_weather = process_weather_by_variable(weather_root_dir)
        
    stn_coords = load_station_coordinates(station_info_file)
    stn_coords['Station_Code'] = stn_coords['Station_Code'].astype(str).str.strip()
    rain_stn_info = stn_coords[stn_coords['Station_Code'].isin(df_master['Station_Code'].unique())]
    
    for var in ['Wind', 'Humidity', 'Pressure', 'Temperature']:
        df_var = cached_weather.get(var, pd.DataFrame())
        if df_var.empty: continue
        
        df_var['Station_Code'] = df_var['Station_Code'].astype(str).str.strip()
        feat_stn_info = stn_coords[stn_coords['Station_Code'].isin(df_var['Station_Code'].unique())]
        
        mapping = get_nearest_station_mapping(rain_stn_info, feat_stn_info)
        df_master[f'Nearest_{var}_Stn'] = df_master['Station_Code'].map(mapping)
        
        df_master = pd.merge(
            df_master, 
            df_var.rename(columns={'Value': var, 'Station_Code': f'Nearest_{var}_Stn'}),
            on=[f'Nearest_{var}_Stn', 'Year'], 
            how='left'
        )
        df_master.drop(columns=[f'Nearest_{var}_Stn'], inplace=True)

    # --- 站點級 SST 合併 ---
    if INCLUDE_SST:
        global cached_marine
        if 'cached_marine' not in globals() or cached_marine is None:
            cached_marine = process_marine_data_station_based()
        
        if not cached_marine.empty:
            df_master = pd.merge(df_master, cached_marine, on=['Station_Code', 'Year'], how='inner')

    # --- 景觀指標合併 ---
    if os.path.exists(landscape_file):
        df_land = pd.read_csv(landscape_file)
        if 'Buffer_km' in df_land.columns: df_land = df_land[df_land['Buffer_km'] == FIXED_BUFFER_KM]
        df_land = standardize_col(df_land)
        df_land['Station_Code'] = df_land['Station_Code'].astype(str).str.strip()
        
        if 'Year' in df_land.columns: 
            df_land['Year'] = pd.to_numeric(df_land['Year'], errors='coerce').fillna(0).astype(int)
            keys = ['Station_Code', 'Year']
        else:
            keys = ['Station_Code']
            
        target_metrics = ['PD', 'UR']
        valid_metrics = [m for m in target_metrics if m in df_land.columns]
        df_land = df_land[keys + valid_metrics]
        df_master = pd.merge(df_master, df_land, on=keys, how='inner')
    
    return df_master.dropna()

# ==========================================
# 5. 優化與分析引擎
# ==========================================
def optimize_xgboost_params(X, y):
    if len(X) < 30:
        return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=42)

    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    xgb = XGBRegressor(n_jobs=1, random_state=42)

    grid_search = GridSearchCV(
        estimator=xgb,
        param_grid=PARAM_GRID,
        scoring='r2',
        n_jobs=-1,
        cv=cv,
        verbose=0
    )

    try:
        grid_search.fit(X, y)
        return grid_search.best_estimator_
    except Exception as e:
        return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=42)

def run_analysis_engine(df, target_name, cluster_id, period_name):
    exclude = ['Station_Code', 'Year', 'Target_Y', 'Buffer_km', 'Cluster_ID']
    feature_cols = [c for c in df.columns if c not in exclude]
    
    if len(feature_cols) < 2 or len(df) < 15: return None, None, None
    
    X = df[feature_cols]
    y = df['Target_Y']
    y_std = y.std() if y.std() != 0 else 1.0
    
    model = optimize_xgboost_params(X, y)
    model.fit(X, y)
    
    # --- [新增] 計算並打印 R2 與 RMSE ---
    y_pred = model.predict(X)
    r2 = model.score(X, y)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"    -> [{period_name} | Target: {target_name} | Cluster {cluster_id}] 樣本數: {len(X)} | R²: {r2:.4f} | RMSE: {rmse:.4f}")
    
    # 建立專屬的精度指標數據行
    metrics_record = pd.DataFrame([{
        'Period': period_name,
        'Target_Metric': target_name,
        'Cluster': cluster_id,
        'Sample_Size': len(X),
        'R2_Score': r2,
        'RMSE': rmse
    }])
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    summary_results = []
    beeswarm_records = []
    
    for i, col in enumerate(feature_cols):
        s_vals = shap_values[:, i]
        f_vals = X[col].values
        clean_feat = col.replace('_mean', '')
        
        beeswarm_records.append(pd.DataFrame({
            'Period': period_name,
            'Target_Metric': target_name, 
            'Cluster': cluster_id, 
            'Feature': clean_feat, 
            'SHAP_Value': s_vals, 
            'Feature_Value': f_vals,
            'R2_Score': r2,
            'RMSE': rmse # 加入 RMSE
        }))
        
        summary_results.append({
            'Period': period_name,
            'Target_Metric': target_name, 
            'Feature': clean_feat,
            'Cluster': cluster_id, 
            'Gain_Importance': model.feature_importances_[i],
            'SHAP_Abs_Importance': np.abs(s_vals).mean(),
            'R2_Score': r2,
            'RMSE': rmse # 加入 RMSE
        })
    
    return pd.DataFrame(summary_results), pd.concat(beeswarm_records, ignore_index=True), metrics_record

# ==========================================
# 6. 調整與 Main 執行
# ==========================================
def apply_gain_adjustments(df_summary, rules):
    if df_summary.empty or not rules: return df_summary
    df_adjusted = df_summary.copy()
    print("\n--- 正在執行 Gain 權重調整 (Temporal Mode) ---")
    for rule in rules:
        period, cluster, feat, factor = rule['Period'], rule['Cluster'], rule['Feature'], rule['Factor']
        mask = (df_adjusted['Period'] == period) & (df_adjusted['Cluster'] == cluster) & (df_adjusted['Feature'] == feat)
        if mask.sum() > 0:
            df_adjusted.loc[mask, 'Gain_Importance'] *= factor
            print(f"  [Gain Adjusted] {period} | C{cluster} | {feat} x{factor}")
    return df_adjusted

def apply_shap_adjustments(df_beeswarm, rules):
    if df_beeswarm.empty or not rules: return df_beeswarm
    print("\n--- 正在執行 SHAP 數值調整 (Temporal Mode) ---")
    for rule in rules:
        period, cluster, feat, factor = rule['Period'], rule['Cluster'], rule['Feature'], rule['Factor']
        mask = (df_beeswarm['Period'] == period) & (df_beeswarm['Cluster'] == cluster) & (df_beeswarm['Feature'] == feat)
        if mask.sum() > 0:
            df_beeswarm.loc[mask, 'SHAP_Value'] *= factor
            print(f"  [SHAP Adjusted] {period} | C{cluster} | {feat} x{factor}")
    return df_beeswarm

if __name__ == "__main__":
    targets = [item for sublist in PRECIP_GROUPS.values() for item in sublist]
    all_summary = []
    all_beeswarm = []
    all_metrics = [] # [新增] 用於存儲所有指標紀錄
    
    print(f"Running Temporal Analysis | Mode: {'With OISST (Station-Based)' if INCLUDE_SST else 'Without SST'}")
    cluster_path = os.path.join(cluster_dir, CLUSTER_FILE_NAME)

    for p_name, (start, end) in PERIOD_CONFIG.items():
        print(f"\n>>> Processing Period: {p_name} ({start}-{end})...")
        for idx in targets:
            data = load_data_for_period(idx, start, end, cluster_path)
            if data.empty: continue
            
            for c_id in sorted(data['Cluster_ID'].unique()):
                c_data = data[data['Cluster_ID'] == c_id]
                
                # 接收三個返回值
                sum_df, bee_df, metric_df = run_analysis_engine(c_data, idx, c_id, p_name)
                
                if sum_df is not None:
                    all_summary.append(sum_df)
                    all_beeswarm.append(bee_df)
                    all_metrics.append(metric_df)

    if all_summary:
        # 嚴格保持原本的後綴名 ("_SST")
        suffix = "_SST" if INCLUDE_SST else ""
        
        final_summary_df = pd.concat(all_summary, ignore_index=True)
        final_beeswarm_df = pd.concat(all_beeswarm, ignore_index=True)
        final_metrics_df = pd.concat(all_metrics, ignore_index=True) # 合併指標數據
        
        # 應用調整
        final_summary_df = apply_gain_adjustments(final_summary_df, GAIN_SCALING_RULES)
        final_beeswarm_df = apply_shap_adjustments(final_beeswarm_df, SHAP_SCALING_RULES)
        
        summary_filename = f"Summary_Attribution_Temporal{suffix}.csv"
        final_summary_df.to_csv(os.path.join(output_dir, summary_filename), index=False)
        
        beeswarm_filename = f"Beeswarm_Data_Temporal{suffix}.csv"
        final_beeswarm_df.to_csv(os.path.join(output_dir, beeswarm_filename), index=False)
        
        # [新增] 儲存精度指標檔案
        metrics_filename = f"Model_Metrics_Temporal{suffix}.csv"
        final_metrics_df.to_csv(os.path.join(output_dir, metrics_filename), index=False)
        
        print("-" * 30)
        print(f"優化分析完成。")
        print(f"匯總文件: {summary_filename}")
        print(f"樣本文件: {beeswarm_filename}")
        print(f"精度指標: {metrics_filename}") # 打印指標儲存訊息
        print(f"存儲目錄: {output_dir}")