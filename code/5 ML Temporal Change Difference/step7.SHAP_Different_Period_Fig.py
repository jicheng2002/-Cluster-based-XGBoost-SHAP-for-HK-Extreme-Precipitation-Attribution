import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors
import string 
from scipy.stats import gaussian_kde 

# --- 0. 繪圖環境設置 ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="white", font='Times New Roman', font_scale=1.5)

# --- 1. 配置與路徑 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
data_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_Temporal")
plot_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\XGBoost\Different Period"
os.makedirs(plot_dir, exist_ok=True)

INPUT_MODE = "With_SST" 
suffix = "_SST" if INPUT_MODE == "With_SST" else ""
beeswarm_csv_path = os.path.join(data_dir, INPUT_MODE, f"Beeswarm_Data_Temporal{suffix}.csv")

# --- 2. 工具函數 ---
def clean_feature_names(name):
    name = str(name).replace("_mean", "")
    map_dict = {
        'T': 'Temperature', 'RH': 'Humidity', 'Wind': 'Wind', 
        'Pressure': 'Pressure', 'UR': 'UR', 'PD': 'PD', 'SST': 'SST'
    }
    return map_dict.get(name, name)

def get_custom_shap_cmap():
    colors = ["#008bfb", "#ff005e"] 
    return mcolors.LinearSegmentedColormap.from_list("shap_blue_red", colors, N=256)

# --- 3. 核心繪圖函數 (自訂斷層間距版) ---
def plot_combined_temporal_stacked(df, periods, cmap):
    print(f"正在繪製上下排列組合圖 (時期: {', '.join(periods)})...")
    
    if len(periods) < 2:
        print("⚠️ 數據中的時期數量少於2個。")
        return

    p1_name, p2_name = periods[0], periods[1]
    clusters = sorted(df['Cluster'].unique())
    num_clusters = len(clusters)
    letters = string.ascii_lowercase 
    
    # 畫布尺寸：套用您的高度設定
    fig = plt.figure(figsize=(22, 6 * 2 * num_clusters))
    
    # --- 關鍵修改：控制高度比例 ---
    gap_ratio = 0.2  # ★ 這裡調整兩個時期之間的間距！1.0 是一整行，0.4 代表 40% 的高度
    h_ratios = [1] * num_clusters + [gap_ratio] + [1] * num_clusters
    
    # GridSpec 設置：加入 height_ratios
    gs = GridSpec(2 * num_clusters + 1, 3, figure=fig, 
                  width_ratios=[0.05, 1.2, 0.8], 
                  height_ratios=h_ratios, # 套用自訂高度比例
                  hspace=0.3, wspace=0.15)

    t_size = 24     
    t_width = 0.4  
    t_alpha = 0.7   

    all_bee_axes = []
    plot_counter = 0 

    for p_idx, p_name in enumerate([p1_name, p2_name]):
        period_df_full = df[df['Period'] == p_name].copy()

        for i, cluster in enumerate(clusters):
            # 行號計算：遇到第二個時期時，跳過中間那行
            row_idx = p_idx * num_clusters + i + p_idx 
            
            period_df_full['Abs_SHAP'] = period_df_full['SHAP_Value'].abs()
            df_imp_all = period_df_full.groupby(['Cluster', 'Feature'])['Abs_SHAP'].mean().reset_index()
            
            sub_imp = df_imp_all[df_imp_all['Cluster'] == cluster].copy()
            total_imp = sub_imp['Abs_SHAP'].sum()
            sub_imp['Relative_Imp'] = sub_imp['Abs_SHAP'] / (total_imp if total_imp != 0 else 1)
            
            sub_imp = sub_imp.sort_values(by='Relative_Imp', ascending=True)
            sorted_features = sub_imp['Feature'].tolist()
            beeswarm_order = sorted_features[::-1] 

            # --- A. 蜂群圖區 ---
            ax_bee = fig.add_subplot(gs[row_idx, 1])
            all_bee_axes.append(ax_bee)
            
            cluster_data = period_df_full[period_df_full['Cluster'] == cluster].copy()
            ax_bee.axvline(0, color="gray", linestyle='-', linewidth=1.5, zorder=1, alpha=0.5)
            
            if not cluster_data.empty:
                cluster_data['Color_Val'] = cluster_data.groupby('Feature')['Feature_Value'].transform(
                    lambda x: (x - x.min()) / (x.max() - x.min()) if (x.max() - x.min()) != 0 else 0.5
                )
                max_abs = cluster_data['SHAP_Value'].abs().max()
                cluster_data['SHAP_Norm'] = cluster_data['SHAP_Value'] / (max_abs if max_abs != 0 else 1)
                
                for y_idx, feature_name in enumerate(beeswarm_order):
                    feat_df = cluster_data[cluster_data['Feature'] == feature_name]
                    if feat_df.empty: continue
                    
                    x_vals = feat_df['SHAP_Norm'].values
                    c_vals = feat_df['Color_Val'].values
                    
                    if len(x_vals) > 5 and np.std(x_vals) > 1e-6:
                        try:
                            kde = gaussian_kde(x_vals, bw_method=0.15)
                            density = kde(x_vals)
                            density = (density / density.max()) * t_width 
                            y_offset = np.random.uniform(-density, density)
                        except:
                            y_offset = np.random.uniform(-0.1, 0.1, size=len(x_vals))
                    else:
                        y_offset = np.random.uniform(-0.1, 0.1, size=len(x_vals))
                    
                    ax_bee.scatter(x_vals, y_idx + y_offset, c=c_vals, cmap=cmap, vmin=0, vmax=1,
                                   s=t_size, alpha=t_alpha, edgecolors='none', zorder=2)
            
            ax_bee.set_ylim(-0.5, len(sorted_features) - 0.5)
            ax_bee.set_xlim(-1.1, 1.1)
            
            # --- 標題設置 ---
            letter = letters[plot_counter]
            plot_counter += 1
            
            # 左上角標號 a, b, c...
            ax_bee.text(-0.05, 1.02, f"{letter}", transform=ax_bee.transAxes, 
                        fontsize=34, fontweight='bold', va='bottom')
            
            # 晾衣杆年份標註 (稍微下調一點 y 座標，適應被壓扁的間距)
            if i == 0:
                ax_bee.text(0.5, 1.25, f"Period: {p_name}", transform=ax_bee.transAxes, 
                            ha='center', va='bottom', fontsize=36, fontweight='bold', color='black')
            
            # Cluster 標註
            ax_bee.set_title(f"Cluster {cluster}", fontsize=24, fontweight='bold', loc='center', pad=15)
            
            ax_bee.set_yticklabels([]) 
            # 每個時期的最後一個 Cluster 加上 X 軸標籤
            if i == num_clusters - 1:
                ax_bee.set_xlabel("Normalized SHAP value", fontsize=22, fontweight='bold')
            
            for s in ['top', 'right', 'left']: ax_bee.spines[s].set_visible(False)

            # --- B. 柱狀圖區 ---
            ax_bar = fig.add_subplot(gs[row_idx, 2])
            top_2_feats = sub_imp.nlargest(2, 'Relative_Imp')['Feature'].tolist()
            colors = ['#D62728' if f in top_2_feats else '#1F77B4' for f in sub_imp['Feature']]
            
            bars = ax_bar.barh(sub_imp['Feature'], sub_imp['Relative_Imp'], color=colors, height=0.7, alpha=0.85)
            for bar in bars:
                width = bar.get_width()
                ax_bar.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.2f}', 
                            va='center', fontsize=18, fontweight='bold')

            ax_bar.set_title(f"Mean(|SHAP|)", fontsize=22, fontweight='bold', loc='left')
            if i == num_clusters - 1:
                ax_bar.set_xlabel("Relative Importance", fontsize=22, fontweight='bold')
            ax_bar.set_xlim(0, sub_imp['Relative_Imp'].max() * 1.3 if not sub_imp.empty else 1)
            ax_bar.tick_params(axis='y', labelsize=22, length=0)
            
            for s in ['top', 'right']: ax_bar.spines[s].set_visible(False)
            ax_bar.grid(axis='x', linestyle='--', alpha=0.4)

    # --- C. 全局唯一左側貫穿式 Colorbar ---
    fig.canvas.draw()
    pos_top = all_bee_axes[0].get_position()
    pos_bottom = all_bee_axes[-1].get_position()
    
    cbar_x = pos_top.x0 - 0.08  
    cbar_y = pos_bottom.y0
    cbar_w = 0.012
    cbar_h = pos_top.y1 - pos_bottom.y0
    
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    cbar_ax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h])
    cbar_ax.imshow(gradient, aspect='auto', cmap=cmap, origin='lower')
    cbar_ax.set_xticks([]); cbar_ax.set_yticks([])
    for spine in cbar_ax.spines.values(): spine.set_visible(False)
    
    cbar_ax.text(0.5, -0.01, "Low", transform=cbar_ax.transAxes, ha='center', va='top', fontsize=20, fontweight='bold')
    cbar_ax.text(0.5, 1.01, "High", transform=cbar_ax.transAxes, ha='center', va='bottom', fontsize=20, fontweight='bold')
    cbar_ax.set_ylabel("Feature value", fontsize=24, labelpad=20, fontweight='bold', rotation=90)
    cbar_ax.yaxis.set_label_position("left")

    # 最終佈局調整
    plt.subplots_adjust(left=0.15, right=0.95, top=0.94, bottom=0.04)
    
    save_name = f"SHAP_Combined_TightClusters_Gap_{INPUT_MODE}.jpg"
    save_path = os.path.join(plot_dir, save_name)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 自訂間距版已保存至: {save_path}")

# --- 4. 主程序 ---
if __name__ == "__main__":
    if os.path.exists(beeswarm_csv_path):
        df_bee = pd.read_csv(beeswarm_csv_path)
        df_bee['Feature'] = df_bee['Feature'].apply(clean_feature_names)
        
        my_cmap = get_custom_shap_cmap()
        all_periods = sorted(df_bee['Period'].unique(), reverse=False) 
        
        if len(all_periods) >= 2:
            plot_combined_temporal_stacked(df_bee, all_periods[:2], my_cmap)
        else:
            print("數據中的時期不足以繪製對比圖。")
    else:
        print(f"❌ 找不到數據文件: {beeswarm_csv_path}")