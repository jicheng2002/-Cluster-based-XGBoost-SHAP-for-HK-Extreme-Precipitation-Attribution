import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. 檔案路徑設定
# ==========================================
# 輸入 CSV 路徑
file_path = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Feature Imporatnce Results\XGBoost_SHAP_FullTime\With_SST\Model_Metrics_SST.csv"

# 指定的專屬出圖資料夾
output_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots"
os.makedirs(output_dir, exist_ok=True) 

if not os.path.exists(file_path):
    print(f"❌ 找不到檔案: {file_path}")
    exit()

# ==========================================
# 2. 數據讀取與分組取均值
# ==========================================
df = pd.read_csv(file_path)

# 按 Cluster 和 Buffer_km 分組，對 R2_Score 和 RMSE 取平均值
df_mean = df.groupby(['Cluster', 'Buffer_km'])[['R2_Score', 'RMSE']].mean().reset_index()

print("=== 各聚類與緩衝區的平均精度 ===")
print(df_mean.to_string(index=False))
print("================================")

# ==========================================
# 💡 樣式大改版：去除內部框線、保留刻度、Times New Roman
# ==========================================
sns.set_theme(style="ticks", font="Times New Roman") 
plt.rcParams['font.family'] = 'Times New Roman'
# 加粗圖表最外圍的座標軸黑線 (可選)
plt.rcParams['axes.linewidth'] = 1.2 
plt.rcParams['axes.edgecolor'] = 'black'

# 為 1km, 3km, 5km 設定漸層配色
buffer_palette = {1: "#A9CCE3", 3: "#2980B9", 5: "#1A5276"} 

# ==========================================
# 3. 繪圖函數：帶有數值標籤的分組長條圖
# ==========================================
def plot_grouped_metric(data, metric_col, title, ylabel, filename, y_padding=1.2):
    plt.figure(figsize=(10, 6))
    
    # 繪製長條圖 (增加 linewidth=1.2 讓黑色邊框更明顯)
    ax = sns.barplot(
        data=data, 
        x='Cluster', 
        y=metric_col, 
        hue='Buffer_km', 
        palette=buffer_palette,
        edgecolor="black",
        linewidth=1.2 
    )
    
    # 強制關閉內部所有網格線
    ax.grid(False)
    
    # 在柱子上添加具體數值
    for p in ax.patches:
        height = p.get_height()
        if height > 0: 
            ax.annotate(f'{height:.3f}', 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='bottom', 
                        fontsize=11, fontweight='bold', color='black', 
                        xytext=(0, 4), textcoords='offset points')

    # 樣式微調
    plt.title(title, fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Cluster Region', fontsize=13, fontweight='bold')
    plt.ylabel(ylabel, fontsize=13, fontweight='bold')
    
    # 調整 Y 軸上限以容納數值標籤
    plt.ylim(0, data[metric_col].max() * y_padding)
    
    # 修改 X 軸標籤顯示
    ax.set_xticklabels([f'Cluster {int(tick.get_text())}' for tick in ax.get_xticklabels()], fontsize=12)
    ax.tick_params(axis='y', labelsize=12)

    # 圖例置底、橫向排列、去除邊框
    plt.legend(
        title='Buffer Radius (km)', 
        loc='upper center',         
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,                     
        frameon=False,              
        prop={'size': 11},
        title_fontproperties={'weight': 'bold', 'size': 11} 
    )

    # 儲存與顯示
    out_path = os.path.join(output_dir, filename)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"✅ 圖表已儲存至: {out_path}")
    plt.show()

# ==========================================
# 4. 生成圖表
# ==========================================
# 繪製平均 R2
plot_grouped_metric(
    data=df_mean, 
    metric_col='R2_Score', 
    title='Average Model Performance (R² Score) ', 
    ylabel='R² Score', 
    filename='Plot_Mean_R2_by_Buffer.png',
    y_padding=1.15
)

# 繪製平均 RMSE
plot_grouped_metric(
    data=df_mean, 
    metric_col='RMSE', 
    title='Average Model Error (RMSE) ', 
    ylabel='Mean RMSE (Lower is Better)', 
    filename='Plot_Mean_RMSE_by_Buffer.png',
    y_padding=1.15
)