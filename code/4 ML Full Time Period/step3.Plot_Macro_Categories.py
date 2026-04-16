import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import shap

# --- 0. 繪圖設置 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_context("paper", font_scale=1.5)
sns.set_style("white")

# --- 1. 參數設置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
precip_dir = os.path.join(base_dir, "Precipitation")
weather_root_dir = os.path.join(base_dir, "HKO_Official_Met_Data")
landscape_file = os.path.join(base_dir, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
cluster_dir = os.path.join(base_dir, "Analysis_Result", "Regional_Classification")
CLUSTER_FILE_NAME = "station_clusters.csv" 
marine_file = os.path.join(weather_root_dir, "HK_Marine_Variables_1985_2025.csv")

START_YEAR = 1985
END_YEAR = 2025

output_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "MultiScale_Attribution")
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "MultiScale_Attribution")
shap_plot_dir = os.path.join(plot_dir, "SHAP_Details")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)
os.makedirs(shap_plot_dir, exist_ok=True)

# 根據您提供的圖片定義分組
PRECIP_GROUPS = {
    "Magnitude": ["PI", "Pmx", "P5days", "P95", "P99"],
    "Frequency": ["Days50", "Days25"],
    "Duration":  ["CRD"],
    "Timing":    ["DatPmx"]
}
CATEGORY_MAP = {m: g for g, ms in PRECIP_GROUPS.items() for m in ms}

# --- 2. 數據處理工具 ---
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

def process_daily_weather_data(root_path):
    if not os.path.exists(root_path): return pd.DataFrame()
    var_mapping = {'Humidity': 'RH', 'Temperature': 'T', 'Wind': 'Wind', 'Pressure': 'Pressure'}
    all_annual_data = []
    for root, _, files in os.walk(root_path):
        for file in files:
            if not file.endswith(".csv") or "Daily_Clean" not in file: continue
            parts = file.split('_')
            station_code = parts[0]
            current_var = next((col for key, col in var_mapping.items() if key.upper() in file.upper()), None)
            if current_var is None: continue
            try:
                df_daily = pd.read_csv(os.path.join(root, file))
                if 'Year' in df_daily.columns and 'Value' in df_daily.columns:
                    df_daily['Value'] = pd.to_numeric(df_daily['Value'], errors='coerce')
                    df_daily['Year'] = pd.to_numeric(df_daily['Year'], errors='coerce')
                    df_annual = df_daily.dropna(subset=['Year']).groupby('Year')['Value'].mean().reset_index()
                    df_annual['Station_Code'] = station_code
                    df_annual['Var_Type'] = current_var
                    all_annual_data.append(df_annual)
            except: pass
    if not all_annual_data: return pd.DataFrame()
    big_df = pd.concat(all_annual_data, ignore_index=True)
    return big_df.pivot_table(index=['Station_Code', 'Year'], columns='Var_Type', values='Value').reset_index()


def load_data_for_buffer(target_index_name, buffer_km, cluster_path):
    if not os.path.exists(cluster_path): return pd.DataFrame()
    df_cluster = pd.read_csv(cluster_path)
    df_cluster = standardize_col(df_cluster)
    if 'Cluster' in df_cluster.columns: df_cluster.rename(columns={'Cluster': 'Cluster_ID'}, inplace=True)
    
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
            df_temp = df_temp[(df_temp['Year'] >= START_YEAR) & (df_temp['Year'] <= END_YEAR)]
            precip_list.append(df_temp[['Station_Code', 'Year', target_index_name]])
        except: pass
    if not precip_list: return pd.DataFrame()
    df_precip = pd.concat(precip_list).rename(columns={target_index_name: 'Target_Y'})
    df_master = pd.merge(df_precip, df_cluster[['Station_Code', 'Cluster_ID']], on='Station_Code', how='inner')
    
    global cached_weather
    if 'cached_weather' not in globals(): cached_weather = process_daily_weather_data(weather_root_dir)
    df_master = pd.merge(df_master, cached_weather, on=['Station_Code', 'Year'], how='inner')

    if os.path.exists(landscape_file):
        df_land = pd.read_csv(landscape_file)
        if 'Buffer_km' in df_land.columns: df_land = df_land[df_land['Buffer_km'] == buffer_km]
        target_metrics = ['PD', 'UR']
        df_land = standardize_col(df_land)
        if 'Year' in df_land.columns: df_land['Year'] = pd.to_numeric(df_land['Year'], errors='coerce').fillna(0).astype(int)
        keys = ['Station_Code', 'Year'] if 'Year' in df_land.columns else ['Station_Code']
        valid_metrics = [m for m in target_metrics if m in df_land.columns]
        df_land = df_land[keys + valid_metrics]
        df_master = pd.merge(df_master, df_land, on=keys, how='inner')
    
    df_marine = process_marine_data()
    if not df_marine.empty: df_master = pd.merge(df_master, df_marine, on='Year', how='inner')
    
    return df_master.dropna()

# --- 3. 雙軌分析引擎 (提取匯總與樣本級數據) ---
def run_analysis_engine(df, target_name, cluster_id, buf_km):
    exclude = ['Station_Code', 'Year', 'Target_Y', 'Buffer_km', 'Cluster_ID']
    feature_cols = [c for c in df.columns if c not in exclude]
    if len(feature_cols) < 2 or len(df) < 15: return None, None, None
    
    X = df[feature_cols]
    y = df['Target_Y']
    y_std = y.std() if y.std() != 0 else 1.0
    
    model = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, n_jobs=-1, random_state=42)
    model.fit(X, y)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    r2 = model.score(X, y)
    
    summary_results = []
    beeswarm_records = []
    
    for i, col in enumerate(feature_cols):
        s_vals = shap_values[:, i]
        f_vals = X[col].values
        clean_feat = col.replace('_mean', '')
        
        # 1. 樣本級數據 (Beeswarm 用)
        beeswarm_records.append(pd.DataFrame({
            'Target_Metric': target_name, 'Cluster': cluster_id, 'Buffer_km': buf_km,
            'Feature': clean_feat, 'SHAP_Value': s_vals, 'Feature_Value': f_vals,
            'R2_Score': r2
        }))
        
        # 2. 匯總級指標 (Heatmap 用)
        summary_results.append({
            'Target_Metric': target_name, 'Feature': clean_feat,
            'Cluster': cluster_id, 'Buffer_km': buf_km,
            'Gain_Importance': model.feature_importances_[i],
            'SHAP_Norm_Impact': np.mean(s_vals) / y_std,
            'SHAP_Abs_Importance': np.abs(s_vals).mean(),
            'SHAP_Pos_Impact': np.mean(s_vals[s_vals > 0]) if any(s_vals > 0) else 0,
            'SHAP_Neg_Impact': np.mean(s_vals[s_vals < 0]) if any(s_vals < 0) else 0,
            'R2_Score': r2
        })

        
    
    return pd.DataFrame(summary_results), pd.concat(beeswarm_records, ignore_index=True), (explainer, shap_values, X)

# --- 5. Main 執行 ---
if __name__ == "__main__":
    buffers = [1, 3, 5]
    targets = [item for sublist in PRECIP_GROUPS.values() for item in sublist]
    all_summary_results = []
    all_beeswarm_data = []
    
    print(f"Starting Multi-Scale Advanced Machine Learning Attribution...")
    cluster_path = os.path.join(cluster_dir, CLUSTER_FILE_NAME)

    for buf in buffers:
        print(f"\n>>> Processing {buf}km Buffer")
        for idx in targets:
            data = load_data_for_buffer(idx, buf, cluster_path)
            if data.empty: continue
            
            for c_id in sorted(data['Cluster_ID'].unique()):
                c_data = data[data['Cluster_ID'] == c_id]
                sum_df, bee_df, shap_bundle = run_analysis_engine(c_data, idx, c_id, buf)
                
                if sum_df is not None:
                    all_summary_results.append(sum_df)
                    all_beeswarm_data.append(bee_df)
                    
                    # 選擇性繪製 SHAP 總體摘要圖
                    if buf == 3 and idx in ["Pmx", "P99", "Days50"]:
                        explainer, shap_values, X = shap_bundle
                        plt.figure(figsize=(10, 6))
                        shap.summary_plot(shap_values, X, show=False)
                        plt.title(f"Mechanism: {idx} | Cluster {c_id} | {buf}km", fontsize=14, pad=20)
                        plt.savefig(os.path.join(shap_plot_dir, f"SHAP_Summary_{idx}_C{c_id}_{buf}km.png"), dpi=300, bbox_inches='tight')
                        plt.close()

    if all_summary_results:
        # 1. 儲存熱力圖用匯總數據
        final_summary = pd.concat(all_summary_results, ignore_index=True)
        final_summary.to_csv(os.path.join(output_dir, "MultiScale_Advanced_SHAP_Attribution1.csv"), index=False)
        
        # 2. 儲存蜂群圖用樣本數據
        final_beeswarm = pd.concat(all_beeswarm_data, ignore_index=True)
        final_beeswarm.to_csv(os.path.join(output_dir, "Beeswarm_Base_Data_Full1.csv"), index=False)
        
        print("\n[Success] Analysis completed.")
        print(f"Summary Data (Heatmap): MultiScale_Advanced_SHAP_Attribution.csv")
        print(f"Sample Data (Beeswarm): Beeswarm_Base_Data_Full.csv")