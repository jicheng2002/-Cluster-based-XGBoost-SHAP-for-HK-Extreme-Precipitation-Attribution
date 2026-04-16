import os
import pandas as pd
import numpy as np
import shap  # 必須安裝
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_squared_error

# --- 1. 路徑設置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
precip_dir = os.path.join(base_dir, "Precipitation")
weather_root_dir = r"D:\A-Projects\Extreme Precipitation HK Project\HKO_Official_Met_Data"
landscape_file = os.path.join(base_dir, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
cluster_file = os.path.join(base_dir, "Analysis_Result", "Regional_Classification", "station_clusters.csv")

# 輸出設置
output_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "MultiScale_Cluster_Final")
os.makedirs(output_dir, exist_ok=True)

STATION_NAME_MAP = {}

# --- 2. 數據處理工具 ---

def get_station_clusters():
    """讀取站點聚類信息"""
    if not os.path.exists(cluster_file):
        print("錯誤：找不到聚類文件")
        return pd.DataFrame()
    df = pd.read_csv(cluster_file)
    df.columns = df.columns.str.strip()
    if 'Station_Code' in df.columns and 'Cluster' in df.columns:
        return df[['Station_Code', 'Cluster']]
    return pd.DataFrame()

def process_daily_weather_data(root_path):
    """緩存氣象數據"""
    if not os.path.exists(root_path): return pd.DataFrame()
    print(" -> Processing Daily Weather Data...")
    var_mapping = {'Humidity': 'RH_mean', 'Temperature': 'T_mean', 'Wind': 'Wind_mean', 'Pressure': 'Pressure_mean'}
    all_annual_data = []
    
    for root, dirs, files in os.walk(root_path):
        for file in files:
            if not file.endswith(".csv") or "Daily_Clean" not in file: continue
            parts = file.split('_')
            if len(parts) < 2: continue
            station_code = parts[0]; station_name = parts[1]
            STATION_NAME_MAP[station_code.upper()] = station_code
            STATION_NAME_MAP[station_name.upper()] = station_code
            
            current_var = None
            for key, col_name in var_mapping.items():
                if key.upper() in file.upper(): current_var = col_name; break
            if current_var is None: continue

            try:
                df_daily = pd.read_csv(os.path.join(root, file))
                if 'Year' in df_daily.columns and 'Value' in df_daily.columns:
                    df_daily['Value'] = pd.to_numeric(df_daily['Value'], errors='coerce')
                    df_daily['Year'] = pd.to_numeric(df_daily['Year'], errors='coerce')
                    df_daily.dropna(subset=['Year'], inplace=True)
                    df_daily['Year'] = df_daily['Year'].astype(int)
                    
                    df_annual = df_daily.groupby('Year')['Value'].mean().reset_index()
                    df_annual['Station_Code'] = station_code
                    df_annual['Var_Type'] = current_var
                    all_annual_data.append(df_annual)
            except: pass

    if not all_annual_data: return pd.DataFrame()
    big_df = pd.concat(all_annual_data, ignore_index=True)
    return big_df.pivot_table(index=['Station_Code', 'Year'], columns='Var_Type', values='Value').reset_index()

def load_data_for_scenario(target_index, buffer_km):
    """
    核心數據加載函數：根據指定的 指標 和 緩衝區 構建數據集
    """
    # A. 降水數據
    index_folder = os.path.join(precip_dir, "Pre_Index", target_index)
    if not os.path.exists(index_folder): return pd.DataFrame()

    precip_list = []
    for f in os.listdir(index_folder):
        if not f.endswith(".csv") or "merged" in f: continue
        parts = f.split('_')
        if len(parts) < 2: continue
        raw_id = parts[1]
        code = STATION_NAME_MAP.get(raw_id.upper(), raw_id)

        try:
            df = pd.read_csv(os.path.join(index_folder, f))
            df['Station_Code'] = code
            df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
            df.dropna(subset=['Year'], inplace=True)
            df['Year'] = df['Year'].astype(int)
            precip_list.append(df[['Station_Code', 'Year', target_index]])
        except: pass

    if not precip_list: return pd.DataFrame()
    df_precip = pd.concat(precip_list).rename(columns={target_index: 'Target_Y'})

    # B. 氣象數據 (使用緩存)
    global cached_weather
    if 'cached_weather' not in globals():
        cached_weather = process_daily_weather_data(weather_root_dir)
    
    # C. 景觀數據 (根據 buffer_km 過濾)
    df_land = pd.DataFrame()
    if os.path.exists(landscape_file):
        df_l = pd.read_csv(landscape_file)
        
        # 1. 篩選緩衝區
        if 'Buffer_km' in df_l.columns: 
            df_l = df_l[df_l['Buffer_km'] == buffer_km]
        
        if 'Year' in df_l.columns:
            df_l['Year'] = pd.to_numeric(df_l['Year'], errors='coerce').dropna().astype(int)
        
        # 2. 統一站點代碼
        if 'Station_Code' in df_l.columns:
             df_l['Station_Code'] = df_l['Station_Code'].apply(lambda x: STATION_NAME_MAP.get(str(x).upper(), x))
        
        # 3. 嚴格只保留 UR 和 PD (無地形)
        valid_cols = [c for c in ['PD', 'UR'] if c in df_l.columns]
        keys = ['Station_Code', 'Year'] if 'Year' in df_l.columns else ['Station_Code']
        df_land = df_l[keys + valid_cols]

    # D. 聚類信息
    df_clusters = get_station_clusters()

    # E. 合併所有數據
    try:
        # Merge 1: Precip + Weather
        df_m = pd.merge(df_precip, cached_weather, on=['Station_Code', 'Year'], how='inner')
        # Merge 2: + Landscape
        if not df_land.empty:
            k = ['Station_Code', 'Year'] if 'Year' in df_land.columns else 'Station_Code'
            df_m = pd.merge(df_m, df_land, on=k, how='inner')
        # Merge 3: + Clusters
        if not df_clusters.empty:
            df_m = pd.merge(df_m, df_clusters, on='Station_Code', how='inner')
            
        return df_m.dropna()
    except Exception as e:
        print(f"Merge Error: {e}")
        return pd.DataFrame()

# --- 3. 模型優化與訓練 ---

def optimize_xgboost(X, y):
    """
    使用 RandomizedSearchCV 進行 5 折交叉驗證優化
    """
    param_dist = {
        'n_estimators': [100, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5, 6],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.1, 1, 5],   # L1 Regularization
        'reg_lambda': [0.1, 1, 5, 10]  # L2 Regularization
    }
    
    xgb = XGBRegressor(objective='reg:squarederror', n_jobs=1, random_state=42)
    
    # 這裡 iter 設為 20 是一個平衡點 (總模型數多達 3*9*3=81 個)
    search = RandomizedSearchCV(
        xgb, 
        param_dist, 
        n_iter=20, 
        cv=5, 
        scoring='neg_mean_squared_error', 
        n_jobs=-1, 
        random_state=42
    )
    search.fit(X, y)
    return search.best_estimator_

def run_scenario_analysis(df, buffer, cluster, target):
    """
    針對特定場景進行訓練，並計算 SHAP
    """
    # 1. 篩選特定聚類的數據
    df_c = df[df['Cluster'] == cluster].copy()
    
    # 數據量檢查
    if len(df_c) < 20: 
        return None

    exclude = ['Station_Code', 'Year', 'Target_Y', 'Buffer_km', 'Cluster']
    features = [c for c in df_c.columns if c not in exclude]
    
    X = df_c[features]
    y = df_c['Target_Y']
    
    # 2. 劃分數據
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. 優化與訓練
    best_model = optimize_xgboost(X_train, y_train)
    
    # 4. 評估
    y_pred = best_model.predict(X_test)
    score = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # 5. [關鍵] SHAP 計算
    # 我們計算平均絕對 SHAP 值 (Mean Absolute SHAP) 作為特徵重要性的度量
    # 這比 Gain 更具備解釋性一致性
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X)
    shap_importance = np.abs(shap_values).mean(axis=0)
    
    # 6. 整理結果 (返回 DataFrame)
    # 同時保存 XGBoost 自帶的 Gain 和 SHAP Importance
    gain_importance = best_model.feature_importances_
    
    res_df = pd.DataFrame({
        'Buffer_km': buffer,
        'Cluster': cluster,
        'Target_Metric': target,
        'Feature': features,
        'Gain_Importance': gain_importance,
        'SHAP_Importance': shap_importance,
        'R2': score,
        'RMSE': rmse,
        'N_Samples': len(df_c)
    })
    
    return res_df

# --- Main ---
if __name__ == "__main__":
    targets = ["PI", "Pmx", "P5days", "P95", "P99", "Days50", "Days25", "CRD", "DatPmx"]
    buffers = [1, 3, 5]
    clusters = [1, 2, 3] # 1:Rural, 2:Transitional, 3:Urban
    
    print("=== 開始多尺度 + 多聚類 + SHAP 分析 ===")
    print("配置: 5-Fold 優化 | 包含正則化 | 剔除地形")
    
    # 預加載氣象數據
    if 'cached_weather' in globals(): del cached_weather
    cached_weather = process_daily_weather_data(weather_root_dir)
    
    all_results = []
    
    # 三層循環：緩衝區 -> 指標 -> 聚類
    total_steps = len(buffers) * len(targets) * len(clusters)
    step = 0
    
    for buf in buffers:
        print(f"\n>>> 正在分析緩衝區: {buf}km")
        
        for tgt in targets:
            # 加載數據 (合併了 Cluster 和 Landscape)
            df_full = load_data_for_scenario(tgt, buf)
            
            if df_full.empty:
                print(f"   [跳過] {tgt}: 無數據")
                step += 3
                continue
                
            for clus in clusters:
                step += 1
                # print(f"   [{step}/{total_steps}] {tgt} - Cluster {clus}...", end="\r")
                
                res_df = run_scenario_analysis(df_full, buf, clus, tgt)
                
                if res_df is not None:
                    all_results.append(res_df)
                else:
                    pass 

    # 保存總表
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        save_path = os.path.join(output_dir, "Summary_MultiScale_Cluster_Master_SHAP.csv")
        final_df.to_csv(save_path, index=False)
        
        print("\n" + "="*50)
        print("所有分析已完成！")
        print(f"訓練模型總數: {len(all_results)} (已過濾數據不足的場景)")
        print(f"結果已保存至: {save_path}")
        print("="*50)
        print("該 CSV 包含 Gain 和 SHAP 兩套重要性指標，可用於後續熱力圖繪製。")
    else:
        print("\n未生成任何有效結果。")