import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 0. 繪圖環境設置 (Times New Roman) ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="white", font='Times New Roman', font_scale=1.4)

# --- 1. 路徑設置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
data_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_FullTime")
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "XGBoost", "FullTime")
os.makedirs(plot_dir, exist_ok=True)

# 輸入文件 (使用您剛剛合併生成的那個包含 SST 的完整文件)
csv_path = os.path.join(data_dir, "Summary_Attribution.csv")

# --- 2. 輔助函數 ---
def clean_feature_names(name):
    name = str(name).replace("_mean", "")
    map_dict = {
        'T': 'Temperature', 'RH': 'Humidity', 'Wind': 'Wind', 
        'Pressure': 'Pressure', 'UR': 'UR', 'PD': 'PD', 'SST': 'SST'
    }
    return map_dict.get(name, name)

# --- 3. 繪圖主程序 ---
def plot_overall_importance_bar(csv_path):
    print("正在繪製 Overall Feature Importance 柱狀圖...")
    
    # 1. 讀取數據
    if not os.path.exists(csv_path):
        # 如果找不到合併文件，嘗試找原始 SST 文件作為備用
        csv_path = os.path.join(data_dir, "With_SST", "Summary_Attribution_SST.csv")
        if not os.path.exists(csv_path):
            print(f"錯誤：找不到數據文件 {csv_path}")
            return

    df = pd.read_csv(csv_path)
    
    # 2. 數據清洗與篩選
    # 篩選 3km Buffer
    if 'Buffer_km' in df.columns:
        df = df[df['Buffer_km'] == 3].copy()
    
    df['Feature'] = df['Feature'].apply(clean_feature_names)
    
    # 3. 計算 Overall Mean Gain
    # Group by Cluster & Feature -> 取所有 Target_Metric 的平均值
    df_overall = df.groupby(['Cluster', 'Feature'])['Gain_Importance'].mean().reset_index()
    
    # 4. 準備畫布
    clusters = sorted(df_overall['Cluster'].unique())
    fig, axes = plt.subplots(1, 3, figsize=(20, 7), sharey=False) # sharey=False 因為排序後特徵順序不同
    plt.subplots_adjust(wspace=0.3)
    
    # 定義顏色
    color_top = '#D62728'  # 紅色 (Top 2)
    color_rest = '#1F77B4' # 藍色 (Rest)
    
    max_gain_val = 0 # 用於統一 X 軸範圍 (可選)

    for i, cluster in enumerate(clusters):
        ax = axes[i]
        
        # 獲取該 Cluster 數據
        sub_df = df_overall[df_overall['Cluster'] == cluster].copy()
        
        # --- 歸一化 (讓總和為 1) ---
        total_gain = sub_df['Gain_Importance'].sum()
        sub_df['Relative_Gain'] = sub_df['Gain_Importance'] / total_gain
        
        # --- 排序 (從高到低) ---
        sub_df = sub_df.sort_values(by='Relative_Gain', ascending=True) # ascending=True 是為了畫橫向圖時長的在上面
        
        # 更新最大值以便統一 X 軸
        max_gain_val = max(max_gain_val, sub_df['Relative_Gain'].max())

        # 準備繪圖數據
        features = sub_df['Feature'].tolist()
        gains = sub_df['Relative_Gain'].tolist()
        
        # --- 設置顏色 ---
        # 因為是 ascending=True (為了 barh 從下往上畫)，所以最後兩個是 Top 2
        colors = [color_rest] * len(features)
        colors[-1] = color_top # Top 1
        colors[-2] = color_top # Top 2
        
        # 繪製橫向柱狀圖
        bars = ax.barh(features, gains, color=colors, height=0.65, edgecolor='none', alpha=0.85)
        
        # --- 樣式美化 ---
        # 標題
        ax.set_title(f"Cluster {cluster}", fontsize=24, fontweight='bold', pad=15)
        
        # 數值標籤 (在柱子末端顯示數值)
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
                    f'{width:.2f}', 
                    ha='left', va='center', fontsize=13, color='#333333')
            
        # 軸設置
        ax.set_xlim(0, max_gain_val * 1.2) # 留出空間給文字
        ax.tick_params(axis='y', labelsize=16, length=0) # 特徵名字體
        ax.tick_params(axis='x', labelsize=12)
        
        # 去邊框
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_visible(True)
        ax.spines['bottom'].set_color('#cccccc')
        
        # 網格
        ax.grid(axis='x', linestyle='--', alpha=0.5, color='gray')
        
        if i == 1:
            ax.set_xlabel("Relative Importance (Normalized Gain)", fontsize=16, labelpad=10, fontweight='bold')
    
    save_path = os.path.join(plot_dir, "BarPlot_Overall_Ranking.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 柱狀圖已保存: {save_path}")

if __name__ == "__main__":
    plot_overall_importance_bar(csv_path)