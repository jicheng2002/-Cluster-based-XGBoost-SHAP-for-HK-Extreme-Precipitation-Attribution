import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# ==========================================
# 0. 繪圖環境設置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_context("paper", font_scale=1.4)
sns.set_style("whitegrid", {'axes.grid': False})

# ==========================================
# 1. 定義指標分類與特徵順序
# ==========================================
PRECIP_GROUPS = {
    "Magnitude": ["PI", "Pmx", "P5days", "P95", "P99"],
    "Frequency": ["Days50", "Days25"],
    "Duration":  ["CRD"],
    "Timing":    ["DatPmx"]
}
# 反向映射表: Metric -> Group
CATEGORY_MAP = {metric: group for group, metrics in PRECIP_GROUPS.items() for metric in metrics}

# 顯示順序
ORDER_FEAT_ALL = ['Temperature', 'Humidity', 'Wind', 'Pressure', 'SST', 'UR', 'PD']
ORDER_BUF = [1, 3, 5]
ORDER_CAT = ["Magnitude", "Frequency", "Duration", "Timing", "Overall"]

# ==========================================
# 2. 路徑設置
# ==========================================
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "XGBoost", "FullTime")
os.makedirs(plot_dir, exist_ok=True)

# [關鍵修改] 直接指定合併後的文件路徑
gain_csv_path = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Feature Imporatnce Results\XGBoost_SHAP_FullTime\Summary_Attribution.csv"

# ==========================================
# 3. 輔助函數
# ==========================================
def clean_feature_names(name):
    """清洗並統一特徵名稱"""
    name = str(name).replace("_mean", "")
    map_dict = {
        'T': 'Temperature', 'Temperature': 'Temperature', 'temp': 'Temperature',
        'RH': 'Humidity', 'Humidity': 'Humidity', 
        'Wind': 'Wind', 'wind': 'Wind',
        'Pressure': 'Pressure', 'pressure': 'Pressure', 'MSLP': 'Pressure',
        'UR': 'UR', 'PD': 'PD', 'SST': 'SST'
    }
    return map_dict.get(name, name)

# ==========================================
# 4. 熱力圖繪圖函數 (含動態 VMAX)
# ==========================================
def plot_gain_heatmap(df, value_col="Gain_Importance"):
    print(">>> 開始繪製 Full-Time Gain 熱力圖...")

    # --- 4.1 數據預處理 ---
    df['Category'] = df['Target_Metric'].map(CATEGORY_MAP)
    
    # 確保特徵名稱清洗
    if 'Feature' in df.columns:
        df['Feature'] = df['Feature'].apply(clean_feature_names)

    # 篩選存在的特徵
    present_features = [f for f in ORDER_FEAT_ALL if f in df['Feature'].unique()]
    
    # --- 4.2 動態計算全局最大值 (VMAX) ---
    # 目的：為了讓顏色對比更明顯，我們預先計算所有歸一化後的權重最大值
    max_vals = []
    
    for cluster in [1, 2, 3]:
        # A. 計算 Buffer 部分的最大值
        sub_buf = df[df['Cluster'] == cluster].groupby(['Buffer_km', 'Feature'])[value_col].mean().reset_index()
        if not sub_buf.empty:
            p_buf = sub_buf.pivot(index='Buffer_km', columns='Feature', values=value_col).fillna(0)
            p_buf_norm = p_buf.div(p_buf.sum(axis=1), axis=0).fillna(0) # 行歸一化
            max_vals.append(p_buf_norm.max().max())
        
        # B. 計算 Category 部分的最大值
        sub_cat = df[(df['Cluster'] == cluster) & (df['Buffer_km'] == 3)]
        if not sub_cat.empty:
            df_g = sub_cat.groupby(['Category', 'Feature'])[value_col].mean().reset_index()
            df_o = sub_cat.groupby(['Feature'])[value_col].mean().reset_index()
            df_o['Category'] = 'Overall'
            df_comb = pd.concat([df_g, df_o], ignore_index=True)
            
            p_cat = df_comb.pivot(index='Category', columns='Feature', values=value_col).fillna(0)
            p_cat_norm = p_cat.div(p_cat.sum(axis=1), axis=0).fillna(0) # 行歸一化
            max_vals.append(p_cat_norm.max().max())

    global_vmax = max(max_vals) if max_vals else 0.6
    print(f"   >>> 自動檢測 VMAX (最大權重佔比): {global_vmax:.2%}")
    
    # --- 4.3 設置畫布 ---
    fig = plt.figure(figsize=(26, 14))
    # 3列Cluster + 1列Colorbar
    gs = GridSpec(2, 4, width_ratios=[1, 1, 1, 0.05], height_ratios=[0.6, 1], wspace=0.15, hspace=0.35)
    
    VMIN = 0.0
    VMAX = global_vmax # 使用動態計算的值
    cmap = "Reds"

    clusters = [1, 2, 3]

    for i, cluster in enumerate(clusters):
        # ---------------------------------------------------
        # 上半部分：Buffer Size 對比 (行: Buffer, 列: Feature)
        # ---------------------------------------------------
        ax_top = fig.add_subplot(gs[0, i])
        
        sub = df[df['Cluster'] == cluster].groupby(['Buffer_km', 'Feature'])[value_col].mean().reset_index()
        pivot = sub.pivot(index='Buffer_km', columns='Feature', values=value_col)
        pivot = pivot.reindex(index=ORDER_BUF, columns=present_features).fillna(0)
        
        # 行歸一化
        pivot = pivot.div(pivot.sum(axis=1), axis=0)
        pivot.index = [f"{x}km" for x in pivot.index]

        sns.heatmap(pivot, annot=True, fmt=".2f", cmap=cmap, vmin=VMIN, vmax=VMAX,
                    cbar=False, linewidths=1.5, linecolor='white', ax=ax_top, 
                    annot_kws={"size": 13, "weight": "bold", "family": "Times New Roman"})
        
        ax_top.set_title(f"Cluster {cluster}", fontsize=24, fontweight='bold', pad=15)
        
        if i == 0: 
            ax_top.set_ylabel("Buffer Sensitivity", fontsize=18, fontweight='bold')
        else: 
            ax_top.set_ylabel(""); ax_top.set_yticks([])
        ax_top.set_xlabel("")
        ax_top.set_xticklabels([]) # 上半部分不顯示X軸標籤，保持整潔

        # ---------------------------------------------------
        # 下半部分：Metric Group 對比 (Buffer=3km)
        # ---------------------------------------------------
        ax_btm = fig.add_subplot(gs[1, i])
        
        df_3km = df[(df['Cluster'] == cluster) & (df['Buffer_km'] == 3)].copy()
        
        if not df_3km.empty:
            df_cat = df_3km.groupby(['Category', 'Feature'])[value_col].mean().reset_index()
            df_ovr = df_3km.groupby(['Feature'])[value_col].mean().reset_index()
            df_ovr['Category'] = 'Overall'
            df_p2 = pd.concat([df_cat, df_ovr], ignore_index=True)
            
            pivot2 = df_p2.pivot(index='Category', columns='Feature', values=value_col)
            pivot2 = pivot2.reindex(index=ORDER_CAT, columns=present_features).fillna(0)
            
            # 行歸一化
            pivot2 = pivot2.div(pivot2.sum(axis=1), axis=0)

            sns.heatmap(pivot2, annot=True, fmt=".2f", cmap=cmap, vmin=VMIN, vmax=VMAX,
                        cbar=False, linewidths=1.5, linecolor='white', ax=ax_btm, 
                        annot_kws={"size": 13, "weight": "bold", "family": "Times New Roman"})
            
            # 分隔線
            if 'UR' in present_features:
                split_idx = present_features.index('UR')
                ax_btm.vlines(x=split_idx, ymin=0, ymax=len(ORDER_CAT), colors='black', linestyles='--', linewidth=1.5)
            
            # Overall 分隔線
            ax_btm.hlines(y=4, xmin=0, xmax=len(present_features), colors='black', linestyles='-', linewidth=2)

            plt.setp(ax_btm.get_xticklabels(), rotation=30, ha='right', fontsize=14, fontweight='bold')
            
            if i == 0: 
                ax_btm.set_ylabel("Metrics (3km Buffer)", fontsize=18, fontweight='bold')
            else: 
                ax_btm.set_ylabel(""); ax_btm.set_yticks([])
            ax_btm.set_xlabel("")
        else:
            ax_btm.text(0.5, 0.5, "No Data for 3km", ha='center', va='center')

    # --- 4.4 Colorbar ---
    cax = fig.add_subplot(gs[:, 3])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(VMIN, VMAX))
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=14)
    cbar.set_label(f'Relative Importance (Normalized Gain)\nMax: {VMAX:.2f}', fontsize=18, fontweight='bold', labelpad=20)

    # 保存
    save_path = os.path.join(plot_dir, "Heatmap_Gain_FullTime.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 熱力圖已保存: {save_path}")
    plt.close()

# ==========================================
# 5. 主程序
# ==========================================
if __name__ == "__main__":
    if os.path.exists(gain_csv_path):
        print(f"正在讀取數據: {gain_csv_path}")
        df_gain = pd.read_csv(gain_csv_path)
        plot_gain_heatmap(df_gain)
    else:
        print(f"❌ 找不到文件: {gain_csv_path}")
        print("請檢查文件路徑是否正確。")