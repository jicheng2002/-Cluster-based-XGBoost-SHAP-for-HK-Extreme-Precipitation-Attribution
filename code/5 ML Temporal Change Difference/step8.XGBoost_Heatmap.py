import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# ==========================================
# 0. 全局繪圖環境設置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_context("paper", font_scale=1.5)
sns.set_style("whitegrid", {'axes.grid': False})

# ==========================================
# 1. 配置參數
# ==========================================

# 1.1 佈局配置
HEATMAP_CONFIG = {
    'subplot_width': 6,   # 單個熱力圖寬度 (英寸)
    'subplot_height': 6,  # 單個熱力圖高度 (英寸)
    'wspace': 0.1,        # 左右子圖間距
    'hspace': 0.25,       # 上下子圖間距
    'cbar_width_ratio': 0.05 
}

# 1.2 特徵排序優先級 (氣象在前 -> 海溫 -> 城市)
ORDER_FEAT_PRIORITY = ['T', 'RH', 'Wind', 'Pressure', 'SST', 'UR', 'PD'] 

# 1.3 降水指標分組 (Target Metric -> Category)
PRECIP_GROUPS = {
    "Magnitude": ["PI", "Pmx", "P5days", "P95", "P99"],
    "Frequency": ["Days50", "Days25"],
    "Duration":  ["CRD"],
    "Timing":    ["DatPmx"]
}
# 反向映射表
CATEGORY_MAP = {metric: group for group, metrics in PRECIP_GROUPS.items() for metric in metrics}
# Y軸顯示順序
ORDER_CAT = ["Magnitude", "Frequency", "Duration", "Timing", "Overall"]

# ==========================================
# 2. 路徑設置
# ==========================================
# 請確保以下路徑指向您的真實文件位置
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
data_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_Temporal")
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "XGBoost", "Different Period", "Heatmap")
os.makedirs(plot_dir, exist_ok=True)

# 模式設置
INPUT_MODE = "With_SST"  # 選項: "With_SST" 或 "Without_SST"
csv_filename = "Summary_Attribution_Temporal_Final.csv" # 請確認您的文件名
gain_csv_path = os.path.join(data_dir, csv_filename)

# ==========================================
# 3. 輔助函數
# ==========================================
def clean_feature_names(name):
    """清洗特徵名稱，使其簡潔統一"""
    name = str(name).replace("_mean", "")
    map_dict = {
        'T': 'T', 'Temperature': 'T', 'temp': 'T',
        'RH': 'RH', 'Humidity': 'RH', 
        'Wind': 'Wind', 'wind': 'Wind',
        'Pressure': 'Pressure', 'pressure': 'Pressure', 'MSLP': 'Pressure',
        'UR': 'UR', 'PD': 'PD', 'SST': 'SST'
    }
    # 如果名稱在字典裡，返回映射值；否則返回原名
    return map_dict.get(name, name)

def get_feature_order(avail_feats):
    """根據優先級列表對特徵進行排序"""
    ordered = [f for f in ORDER_FEAT_PRIORITY if f in avail_feats]
    remaining = [f for f in avail_feats if f not in ordered]
    return ordered + remaining

# ==========================================
# 4. 核心繪圖邏輯
# ==========================================
def plot_matrix_heatmap(df):
    print(">>> 開始繪製時空特徵重要性熱力圖...")
    
    # --- 4.1 數據預處理 ---
    # 映射分類
    df['Category'] = df['Target_Metric'].map(CATEGORY_MAP)
    # 清洗特徵名
    df['Feature'] = df['Feature'].apply(clean_feature_names)
    
    # 獲取排序後的特徵列表
    avail_feats = df['Feature'].unique()
    sorted_feats = get_feature_order(avail_feats)
    
    # 計算每個指標類別(Category)的平均 Gain
    df_grouped = df.groupby(['Period', 'Cluster', 'Category', 'Feature'])['Gain_Importance'].mean().reset_index()
    
    # 計算 Overall (所有指標的平均)
    df_overall = df.groupby(['Period', 'Cluster', 'Feature'])['Gain_Importance'].mean().reset_index()
    df_overall['Category'] = 'Overall'
    
    # 合併數據
    df_final = pd.concat([df_grouped, df_overall], ignore_index=True)
    
    # 獲取唯一的時期和聚類
    periods = sorted(df_final['Period'].unique())
    clusters = sorted(df_final['Cluster'].unique())
    n_rows = len(periods)
    n_cols = len(clusters)

    # --- 4.2 動態計算全局顏色範圍 (Global Max) ---
    print("   [Step 1] 計算全局最大值以統一色標...")
    calculated_max_vals = []
    
    for period in periods:
        for cluster in clusters:
            sub = df_final[(df_final['Period'] == period) & (df_final['Cluster'] == cluster)]
            if sub.empty: continue
            
            # 構建透視表
            p_temp = sub.pivot(index='Category', columns='Feature', values='Gain_Importance')
            # 補全缺失行列，確保結構一致
            p_temp = p_temp.reindex(index=ORDER_CAT, columns=sorted_feats).fillna(0)
            
            # 行歸一化 (Row Normalization): 每個 Category 內部權重和為 1
            p_norm = p_temp.div(p_temp.sum(axis=1), axis=0).fillna(0)
            
            # 記錄該子圖的最大值
            calculated_max_vals.append(p_norm.max().max())
    
    # 設置顏色映射上限 (vmax)
    global_vmax = max(calculated_max_vals) if calculated_max_vals else 0.5
    print(f"   >>> 檢測到歸一化後的最大 Gain 佔比: {global_vmax:.2%}")
    print(f"   >>> 顏色映射範圍: 0 ~ {global_vmax:.4f}")

    # --- 4.3 設置畫布 ---
    total_width = n_cols * HEATMAP_CONFIG['subplot_width'] + 2 
    total_height = n_rows * HEATMAP_CONFIG['subplot_height']
    
    fig = plt.figure(figsize=(total_width, total_height))
    gs = GridSpec(n_rows, n_cols + 1, 
                  width_ratios=[1] * n_cols + [HEATMAP_CONFIG['cbar_width_ratio']], 
                  wspace=HEATMAP_CONFIG['wspace'], 
                  hspace=HEATMAP_CONFIG['hspace'])
    
    cmap = "Reds"
    vmin = 0
    vmax = global_vmax
    
    # --- 4.4 循環繪製子圖 ---
    for row_idx, period in enumerate(periods):
        for col_idx, cluster in enumerate(clusters):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            
            # 篩選數據
            sub = df_final[(df_final['Period'] == period) & (df_final['Cluster'] == cluster)]
            
            # 透視表
            pivot = sub.pivot(index='Category', columns='Feature', values='Gain_Importance')
            pivot = pivot.reindex(index=ORDER_CAT, columns=sorted_feats).fillna(0)
            
            # 行歸一化 (關鍵步驟)
            pivot = pivot.div(pivot.sum(axis=1), axis=0).fillna(0)
            
            # 繪製熱力圖
            sns.heatmap(pivot, annot=True, fmt=".2f", cmap=cmap, vmin=vmin, vmax=vmax,
                        cbar=False, linewidths=1.5, linecolor='white', ax=ax, 
                        annot_kws={"size": 14, "weight": "normal", "family": "Times New Roman"})
            
            # --- 樣式美化 ---
            # 標題 (僅第一行顯示 Cluster)
            if row_idx == 0:
                ax.set_title(f"Cluster {cluster}", fontsize=26, fontweight='bold', pad=20)
            
            # X軸標籤 (僅最後一行顯示特徵名)
            if row_idx == n_rows - 1:
                ax.set_xticklabels(pivot.columns, rotation=0, fontsize=14, fontweight='bold')
            else:
                ax.set_xticklabels([])
            
            # Y軸標籤與時期標註 (僅第一列顯示)
            if col_idx == 0:
                ax.set_yticklabels(pivot.index, rotation=0, fontsize=14, fontweight='bold')
                ax.set_ylabel("") 
                # 在左側添加時期標籤 (縱向)
                ax.text(-0.35, 0.5, period, transform=ax.transAxes, 
                        fontsize=22, fontweight='bold', rotation=90, va='center', ha='center')
            else:
                ax.set_yticklabels([])
                ax.set_ylabel("")
            
            ax.set_xlabel("") 
            
            # 添加特徵分隔虛線 (區分氣象與城市因子)
            if 'UR' in sorted_feats:
                split_idx = sorted_feats.index('UR')
                ax.vlines(x=split_idx, ymin=0, ymax=len(ORDER_CAT), colors='black', linestyles='--', linewidth=1.5)
            
            # 添加 Overall 分隔實線
            if 'Overall' in ORDER_CAT:
                overall_idx = ORDER_CAT.index('Overall')
                ax.hlines(y=overall_idx, xmin=0, xmax=len(sorted_feats), colors='black', linestyles='-', linewidth=2)

    # --- 4.5 添加共用 Colorbar ---
    cax = fig.add_subplot(gs[:, n_cols])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=14)
    # 標註最大值含義
    cbar.set_label(f'Relative Importance (Row Normalized)\nMax Value: {vmax:.2f}', fontsize=16, labelpad=15)
    
    # --- 4.6 保存 ---
    save_name = f"Heatmap_Temporal_{INPUT_MODE}_GlobalScale.jpg"
    save_path = os.path.join(plot_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 熱力圖已成功保存至: {save_path}")
    plt.close()

# ==========================================
# 5. 主程序入口
# ==========================================
if __name__ == "__main__":
    if os.path.exists(gain_csv_path):
        print(f"正在讀取數據: {gain_csv_path}")
        df_gain = pd.read_csv(gain_csv_path)
        
        # 檢查關鍵列是否存在
        required_cols = ['Period', 'Cluster', 'Target_Metric', 'Feature', 'Gain_Importance']
        if all(col in df_gain.columns for col in required_cols):
            plot_matrix_heatmap(df_gain)
        else:
            print(f"錯誤: CSV 文件缺少必要的列。需要: {required_cols}")
    else:
        print(f"錯誤: 找不到文件 {gain_csv_path}")
        print("請檢查路徑設置是否正確。")