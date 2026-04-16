import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# --- 1. File Paths (保持不變) ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
precip_dir = os.path.join(base_dir, "Precipitation")

weather_file = r"D:\A-Projects\Extreme Precipitation HK Project\ERA5_Data_Monthly\Station_Climate_Variables_Annual_Cleaned.csv"
landscape_file = os.path.join(base_dir, "Landuse HKSAR", "HKSAR_Landscape_Metrics_FINAL_NumPy.csv")
terrain_file = os.path.join(base_dir, "Terrain_HK", "Terrain_Statistics_Output_v3.csv") 

output_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "Buffer_Performance_Comparison") 
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "Buffer_Comparison")
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

# --- 2. Data Loading & Analysis Functions (保持不變) ---
def load_and_merge_data(target_index_name, buffer_km):
    # (省略中間代碼，與之前完全一致，只為了節省空間)
    # A. Precip
    index_folder = os.path.join(precip_dir, "Pre_Index", target_index_name)
    if not os.path.exists(index_folder): return pd.DataFrame()
    precip_list = []
    for f in os.listdir(index_folder):
        if not f.endswith(".csv") or "merged" in f: continue
        parts = f.split('_')
        if len(parts) < 2 or not f.startswith("rf_"): continue
        try:
            df_temp = pd.read_csv(os.path.join(index_folder, f))
            df_temp['Station_Code'] = parts[1]
            if target_index_name in df_temp.columns and 'Year' in df_temp.columns:
                precip_list.append(df_temp[['Station_Code', 'Year', target_index_name]])
        except: pass
    if not precip_list: return pd.DataFrame()
    df_precip = pd.concat(precip_list)
    df_precip.rename(columns={target_index_name: 'Target_Y'}, inplace=True)

    # B. Weather
    if os.path.exists(weather_file):
        df_weather = pd.read_csv(weather_file)
        weather_cols = ['Station_Code', 'Year', 'T_mean', 'Wind_mean', 'RH_mean', 'Pressure_mean', 'Sensible_Heat', 'Latent_Heat']
        df_weather = df_weather[[c for c in weather_cols if c in df_weather.columns]]
    else: df_weather = pd.DataFrame()

    # C. Landscape
    if os.path.exists(landscape_file):
        df_land = pd.read_csv(landscape_file)
        if 'Buffer_km' in df_land.columns: 
            df_land = df_land[df_land['Buffer_km'] == buffer_km]
        metrics = ['UR', 'PD', 'SE', 'LPI', 'PLADJ']
        keys = ['Station_Code', 'Year'] if 'Year' in df_land.columns else ['Station_Code']
        df_land = df_land[keys + [m for m in metrics if m in df_land.columns]]
        df_land.rename(columns={m: f"{m}_{buffer_km}km" for m in metrics}, inplace=True)
    else: df_land = pd.DataFrame()

    # D. Terrain
    if os.path.exists(terrain_file):
        df_terrain = pd.read_csv(terrain_file)
        df_terrain.columns = df_terrain.columns.str.strip()
        possible_names = ['Station_Co', 'Station', 'ID', 'Station_ID', 'Code']
        if 'Station_Code' not in df_terrain.columns:
            for name in possible_names:
                if name in df_terrain.columns:
                    df_terrain.rename(columns={name: 'Station_Code'}, inplace=True)
                    break
        if 'Station_Code' in df_terrain.columns:
            keywords = ['Elev', 'Slope', 'Aspect']
            search_str = f"{buffer_km}km"
            feat = [c for c in df_terrain.columns if search_str in c and any(k in c for k in keywords)]
            df_terrain = df_terrain[['Station_Code'] + feat]
        else: df_terrain = pd.DataFrame()
    else: df_terrain = pd.DataFrame()

    # E. Merge
    try:
        df_master = pd.merge(df_precip, df_weather, on=['Station_Code', 'Year'], how='inner')
        merge_on_land = ['Station_Code', 'Year'] if 'Year' in df_land.columns else 'Station_Code'
        df_master = pd.merge(df_master, df_land, on=merge_on_land, how='inner')
        df_master = pd.merge(df_master, df_terrain, on='Station_Code', how='inner')
        return df_master.dropna()
    except: return pd.DataFrame()

def run_xgboost_analysis(df):
    exclude = ['Station_Code', 'Year', 'Target_Y', 'Buffer_km']
    feature_cols = [c for c in df.columns if c not in exclude]
    X = df[feature_cols]
    y = df['Target_Y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    xgb_model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, gamma=0.1, n_jobs=-1, random_state=42, objective='reg:squarederror')
    xgb_model.fit(X_train, y_train)
    y_pred = xgb_model.predict(X_test)
    score = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return score, rmse

# --- 3. Comparison Plotting Function (關鍵修改區) ---
def plot_buffer_comparison(results_df):
    """
    繪製分組柱狀圖對比不同 Buffer 的 R2 Score (Times New Roman 強制版)
    """
    
    # === 【關鍵步驟】: 先設定 Style，再設定字體，確保不被覆蓋 ===
    sns.set_style("ticks") 
    
    # 強制更新 matplotlib 全局參數
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "axes.unicode_minus": False,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 24
    })
    
    # 創建畫布
    fig, ax = plt.subplots(figsize=(14, 9))
    
    # 定義顏色
    palette = {1: '#404E88', 3: '#2A8B88', 5: '#69BE72'}
    
    # 繪製柱狀圖
    bar_plot = sns.barplot(
        data=results_df, 
        x='Target', 
        y='R2_Score', 
        hue='Buffer_km', 
        palette=palette,
        edgecolor='black', # 柱子邊框顏色：黑色
        linewidth=1.2,     # 柱子邊框粗細
        ax=ax
    )
    
    # 標題和標籤 (顯式指定字體屬性，雙重保險)
    font_title = {'family': 'Times New Roman', 'weight': 'bold', 'size': 24}
    font_label = {'family': 'Times New Roman', 'weight': 'bold', 'size': 18}
    
    ax.set_title('Model Performance Comparison ($R^2$) by Buffer Size', fontdict=font_title, pad=25)
    ax.set_xlabel('Precipitation Indices', fontdict=font_label, labelpad=15)
    ax.set_ylabel('$R^2$ Score', fontdict=font_label, labelpad=15)
    ax.set_ylim(0, 1.05)
    
    # 設置刻度字體 (遍歷設置，確保萬無一失)
    for tick in ax.get_xticklabels():
        tick.set_fontname("Times New Roman")
    for tick in ax.get_yticklabels():
        tick.set_fontname("Times New Roman")

    # 外框線設置 (Spines) - 黑色實線
    for spine in ['top', 'bottom', 'left', 'right']:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(1.5)

    # 圖例設置 (移除外框 frameon=False)
    # 並手動設置圖例文字字體
    legend = plt.legend(title='Buffer Size (km)', loc='upper right', frameon=False)
    plt.setp(legend.get_title(), fontname='Times New Roman', fontsize=16, fontweight='bold')
    plt.setp(legend.get_texts(), fontname='Times New Roman', fontsize=14)
    
    # 網格線 (僅Y軸，底層)
    ax.yaxis.grid(True, linestyle='--', which='major', color='grey', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # 標註數值
    for container in bar_plot.containers:
        # bar_label 無法直接傳 fontname，通過 fontsize 控制，字體會跟隨全局 rcParams
        bar_plot.bar_label(container, fmt='%.2f', padding=4, fontsize=12, fontweight='bold')

    plt.tight_layout()
    
    # 存檔
    save_path = os.path.join(plot_dir, "Buffer_Performance_Comparison_TimesNewRoman.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n=== Saved Plot to: {save_path} ===")
    plt.show()

# --- Main (保持不變) ---
if __name__ == "__main__":
    targets = ["PI", "Pmx", "P5days", "P95", "P99", "Days50", "Days25", "CRD", "DatPmx"]
    buffers = [1, 3, 5]
    summary_results = []

    print(f"Starting Analysis...")
    
    for idx in targets:
        print(f"\nProcessing {idx}...")
        for buf in buffers:
            print(f"  -> {buf}km...", end=" ")
            data = load_and_merge_data(idx, buf)
            if not data.empty and len(data) > 20:
                r2, rmse = run_xgboost_analysis(data)
                summary_results.append({'Target': idx, 'Buffer_km': buf, 'R2_Score': r2, 'RMSE': rmse})
                print(f"R2={r2:.2f}")
            else:
                summary_results.append({'Target': idx, 'Buffer_km': buf, 'R2_Score': 0, 'RMSE': 0})
                print("Skip")

    if summary_results:
        df_results = pd.DataFrame(summary_results)
        df_results.to_csv(os.path.join(output_dir, "Buffer_Comparison_Summary.csv"), index=False)
        plot_buffer_comparison(df_results)