import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import matplotlib.colors as mcolors
from scipy.stats import gaussian_kde  # 用於計算密度的核心套件
import string # 用於生成字母標註

# --- 0. 繪圖環境設置 (Times New Roman) ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="white", font='Times New Roman', font_scale=1.4)

# --- 1. 定義指標分類 ---
PRECIP_GROUPS = {
    "Magnitude": ["PI", "Pmx", "P5days", "P95", "P99"],
    "Frequency": ["Days50", "Days25"],
    "Duration":  ["CRD"],
    "Timing":    ["DatPmx"]
}
CATEGORY_MAP = {metric: group for group, metrics in PRECIP_GROUPS.items() for metric in metrics}


# ==========================================
# --- 1.5 🌟 專屬視覺參數控制台 🌟 ---
# ==========================================
CATEGORY_VISUAL_PARAMS = {
    "Magnitude": {"s": 16,  "width": 0.20, "alpha": 0.6},  
    "Frequency": {"s": 16,  "width": 0.20, "alpha": 0.6},  
    "Duration":  {"s": 24, "width": 0.10, "alpha": 0.8},  
    "Timing":    {"s": 24, "width": 0.10, "alpha": 0.8}   
}

# 這是針對「總圖 (3行佈局)」的獨立參數
TOTAL_PLOT_PARAMS = {"s": 16, "width": 0.15, "alpha": 0.6}


# --- 2. 路徑與配置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
data_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_FullTime")
plot_dir = os.path.join(base_dir, "Analysis_Result", "Plots", "XGBoost", "FullTime")
os.makedirs(plot_dir, exist_ok=True)

# 數據源選擇
beeswarm_csv_path = os.path.join(data_dir, "With_SST", "Beeswarm_Data_SST.csv")
# beeswarm_csv_path = os.path.join(data_dir, "Without_SST", "Beeswarm_Data.csv")

ORDER_FEAT_ALL = ['Temperature', 'Humidity', 'Wind', 'Pressure', 'SST', 'UR', 'PD']

def clean_feature_names(name):
    name = str(name).replace("_mean", "")
    map_dict = {
        'T': 'Temperature', 'RH': 'Humidity', 'Wind': 'Wind', 
        'Pressure': 'Pressure', 'UR': 'UR', 'PD': 'PD', 'SST': 'SST'
    }
    return map_dict.get(name, name)

# --- [自定義顏色映射] 經典 SHAP 純藍到純紅 ---
def get_custom_shap_cmap():
    colors = ["#008bfb", "#ff005e"] 
    return mcolors.LinearSegmentedColormap.from_list("shap_blue_red", colors, N=256)


# ==========================================
# 圖表 1: 【修改】上下合併的 6x2 分維度組合圖 (所有 Cluster 合併)
# ==========================================
def plot_cluster_detailed_combined(df, cmap):
    print("正在將所有 Cluster 的分維度圖表上下合併，並統一標號 (a 到 l)...")
    
    clusters = sorted(df['Cluster'].unique())
    groups = list(PRECIP_GROUPS.keys())  # ['Magnitude', 'Frequency', 'Duration', 'Timing']
    
    # 獲取小寫字母列表 ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l']
    letters = string.ascii_lowercase
    
    n_clusters = len(clusters)
    
    # 畫布高度按 Cluster 數量等比放大 (原本是 16，現在 3 個 Cluster 放大為 46)
    fig = plt.figure(figsize=(26, 15 * n_clusters))
    
    # GridSpec 設置: 行數 = Cluster數 * 2
    gs = GridSpec(n_clusters * 2, 6, figure=fig, 
                  width_ratios=[0.02, 1.2, 1, 0.2, 1.2, 1], 
                  hspace=0.45, wspace=0.1)

    for c_idx, cluster in enumerate(clusters):
        print(f"  -> 正在處理 Cluster {cluster} ...")
        axes_cbar = []

        for g_idx, group in enumerate(groups):
            # 計算在全局 GridSpec 中的行號 (每個 Cluster 佔 2 行)
            row = c_idx * 2 + g_idx // 2
            col_bee = 1 if g_idx % 2 == 0 else 4
            col_bar = 2 if g_idx % 2 == 0 else 5

            ax_bee = fig.add_subplot(gs[row, col_bee])
            ax_bar = fig.add_subplot(gs[row, col_bar])
            
            if g_idx % 2 == 0:
                axes_cbar.append(ax_bee)

            cat_df = df[(df['Cluster'] == cluster) & (df['Category'] == group)].copy()

            if cat_df.empty:
                ax_bee.axis('off')
                ax_bar.axis('off')
                continue

            # --- 讀取該維度的專屬視覺參數 ---
            v_params = CATEGORY_VISUAL_PARAMS.get(group, {"s": 9, "width": 0.15, "alpha": 0.7})
            pt_size = v_params["s"]
            pt_width = v_params["width"]
            pt_alpha = v_params["alpha"]

            # 1. 計算相對重要性
            cat_df['Abs_SHAP'] = cat_df['SHAP_Value'].abs()
            sub_imp = cat_df.groupby('Feature')['Abs_SHAP'].mean().reset_index()
            total_imp = sub_imp['Abs_SHAP'].sum()
            sub_imp['Relative_Imp'] = sub_imp['Abs_SHAP'] / total_imp if total_imp > 0 else 0
            
            sub_imp = sub_imp.sort_values(by='Relative_Imp', ascending=True)
            sorted_features = sub_imp['Feature'].tolist()

            # --- A. 左側：KDE Beeswarm ---
            ax_bee.axvline(0, color="gray", linestyle='-', linewidth=1.5, zorder=1, alpha=0.5)
            
            cat_df['Color_Val'] = cat_df.groupby('Feature')['Feature_Value'].transform(
                lambda x: (x - x.min()) / (x.max() - x.min()) if (x.max() - x.min()) != 0 else 0.5
            )

            for y_idx, feature_name in enumerate(sorted_features):
                feat_df = cat_df[cat_df['Feature'] == feature_name]
                if feat_df.empty: continue
                
                x_vals = feat_df['SHAP_Norm'].values
                c_vals = feat_df['Color_Val'].values
                
                # KDE 計算密度
                if len(x_vals) > 5 and np.std(x_vals) > 1e-6:
                    try:
                        kde = gaussian_kde(x_vals, bw_method=0.15)
                        density = kde(x_vals)
                        density = (density / density.max()) * pt_width 
                        y_offset = np.random.uniform(-density, density)
                    except:
                        y_offset = np.random.uniform(-0.1, 0.1, size=len(x_vals))
                else:
                    y_offset = np.random.uniform(-0.1, 0.1, size=len(x_vals))
                
                y_vals = y_idx + y_offset
                
                # 動態應用專屬點大小 (pt_size) 與透明度 (pt_alpha)
                ax_bee.scatter(x_vals, y_vals, c=c_vals, cmap=cmap, vmin=0, vmax=1,
                               s=pt_size, alpha=pt_alpha, edgecolors='none', zorder=2)
            
            ax_bee.set_ylim(-0.5, len(sorted_features) - 0.5)
            ax_bee.set_xlim(-1.1, 1.1)
            
            # --- 【新增】全局統一標號 (a 到 l) ---
            letter_idx = c_idx * len(groups) + g_idx
            letter = letters[letter_idx]
            ax_bee.set_title(letter, loc='left', fontsize=26, fontweight='bold')
            # 標題加上 Cluster 標識，避免混淆
            ax_bee.set_title(f"Cluster {cluster} - {group}", fontsize=22, fontweight='bold', loc='center')
            
            ax_bee.set_yticks(range(len(sorted_features)))
            ax_bee.set_yticklabels([]) 
            ax_bee.set_xlabel("Normalized SHAP value", fontsize=14)
            for s in ['top', 'right', 'left']: ax_bee.spines[s].set_visible(False)

            # --- B. 右側：Feature Importance Bar ---
            top_2_feats = sub_imp.nlargest(2, 'Relative_Imp')['Feature'].tolist()
            colors = ['#D62728' if f in top_2_feats else '#1F77B4' for f in sub_imp['Feature']]
            
            bars = ax_bar.barh(sub_imp['Feature'], sub_imp['Relative_Imp'], color=colors, height=0.7, alpha=0.85)
            
            for bar in bars:
                width = bar.get_width()
                ax_bar.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.2f}', 
                            va='center', fontsize=12, fontweight='bold')

            ax_bar.set_title(f"Mean(|SHAP|)", fontsize=18, fontweight='bold', loc='left')
            ax_bar.set_xlabel("Relative Importance", fontsize=14)
            ax_bar.set_xlim(0, sub_imp['Relative_Imp'].max() * 1.3 if sub_imp['Relative_Imp'].max() > 0 else 1)
            ax_bar.tick_params(axis='y', labelsize=16, length=0)
            for s in ['top', 'right']: ax_bar.spines[s].set_visible(False)
            ax_bar.grid(axis='x', linestyle='--', alpha=0.4)

        # --- C. 貫穿式 Colorbar (每個 Cluster 擁有獨立的 Colorbar) ---
        fig.canvas.draw()
        pos_top = axes_cbar[0].get_position()
        pos_bottom = axes_cbar[-1].get_position()
        
        cbar_x = pos_top.x0 - 0.035 
        cbar_y = pos_bottom.y0
        cbar_w = 0.01
        cbar_h = pos_top.y1 - pos_bottom.y0
        
        cbar_ax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h])
        gradient = np.linspace(0, 1, 256).reshape(-1, 1)
        cbar_ax.imshow(gradient, aspect='auto', cmap=cmap, origin='lower')
        cbar_ax.set_xticks([]); cbar_ax.set_yticks([])
        for spine in cbar_ax.spines.values(): spine.set_visible(False)
        
        cbar_ax.text(0.5, -0.02, "Low", transform=cbar_ax.transAxes, ha='center', va='top', fontsize=14)
        cbar_ax.text(0.5, 1.02, "High", transform=cbar_ax.transAxes, ha='center', va='bottom', fontsize=14)
        cbar_ax.set_ylabel("Feature value", fontsize=16, labelpad=-55, fontweight='bold', rotation=90)
        cbar_ax.yaxis.set_label_position("left")

    suffix = "_SST" if "SST" in beeswarm_csv_path else ""
    save_path = os.path.join(plot_dir, f"SHAP_Detailed_Combined_All_Clusters{suffix}_Density.jpg")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 上下合併的 6x2 分維度圖表已保存: {save_path}")


# ==========================================
# 圖表 2: Final Paper Layout Combined Plot (總圖 - 保持不變)
# ==========================================
def plot_beeswarm_and_bar_combined(df, cmap):
    print("正在繪製最終優化版總圖 (KDE樹葉狀 + 最左側 Colorbar + 右側顯示標籤)...")
    
    clusters = sorted(df['Cluster'].unique())
    letters = string.ascii_lowercase # 用於總圖的 a, b, c
    
    fig = plt.figure(figsize=(24, 18))
    gs = GridSpec(len(clusters), 3, figure=fig, 
                  width_ratios=[0.02, 1.2, 1], 
                  hspace=0.3, wspace=0.15)

    df_abs = df.copy()
    df_abs['Abs_SHAP'] = df_abs['SHAP_Value'].abs()
    df_imp_all = df_abs.groupby(['Cluster', 'Feature'])['Abs_SHAP'].mean().reset_index()

    axes_bee = []
    
    # 讀取總圖的專屬視覺參數
    t_size = TOTAL_PLOT_PARAMS["s"]
    t_width = TOTAL_PLOT_PARAMS["width"]
    t_alpha = TOTAL_PLOT_PARAMS["alpha"]

    for i, cluster in enumerate(clusters):
        sub_imp = df_imp_all[df_imp_all['Cluster'] == cluster].copy()
        total_imp = sub_imp['Abs_SHAP'].sum()
        sub_imp['Relative_Imp'] = sub_imp['Abs_SHAP'] / total_imp
        
        sub_imp = sub_imp.sort_values(by='Relative_Imp', ascending=True)
        sorted_features = sub_imp['Feature'].tolist()

        # --- A. 中間：Custom Density Scatter ---
        ax_bee = fig.add_subplot(gs[i, 1])
        axes_bee.append(ax_bee)
        cluster_data = df[df['Cluster'] == cluster].copy()
        
        ax_bee.axvline(0, color="gray", linestyle='-', linewidth=1.5, zorder=1, alpha=0.5)
        
        if not cluster_data.empty:
            cluster_data['Color_Val'] = cluster_data.groupby('Feature')['Feature_Value'].transform(
                lambda x: (x - x.min()) / (x.max() - x.min()) if (x.max() - x.min()) != 0 else 0.5
            )
            
            for y_idx, feature_name in enumerate(sorted_features):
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
                
                y_vals = y_idx + y_offset
                
                ax_bee.scatter(
                    x_vals, y_vals, c=c_vals, cmap=cmap, vmin=0, vmax=1,
                    s=t_size, alpha=t_alpha, edgecolors='none', zorder=2
                )
        
        ax_bee.set_ylim(-0.5, len(sorted_features) - 0.5)
        ax_bee.set_xlim(-1.1, 1.1)
        
        # --- 添加左上角標註 a, b, c ---
        letter = letters[i]
        ax_bee.set_title(letter, loc='left', fontsize=26, fontweight='bold')
        ax_bee.set_title(f"Cluster {cluster}", fontsize=20, fontweight='bold', loc='center')
        
        ax_bee.set_ylabel("")
        
        ax_bee.set_yticks(range(len(sorted_features)))
        ax_bee.set_yticklabels([])
        ax_bee.set_xlabel("Normalized SHAP value" if i == len(clusters)-1 else "", fontsize=16)
        
        for s in ['top', 'right', 'left']: ax_bee.spines[s].set_visible(False)

        # --- B. 右側：Feature Importance Bar ---
        ax_bar = fig.add_subplot(gs[i, 2])
        
        top_2_feats = sub_imp.nlargest(2, 'Relative_Imp')['Feature'].tolist()
        colors = ['#D62728' if f in top_2_feats else '#1F77B4' for f in sub_imp['Feature']]
        
        bars = ax_bar.barh(sub_imp['Feature'], sub_imp['Relative_Imp'], color=colors, height=0.7, alpha=0.85)
        
        for bar in bars:
            width = bar.get_width()
            ax_bar.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.2f}', 
                        va='center', fontsize=14, fontweight='bold')

        ax_bar.set_title(f"Mean(|SHAP value|)", fontsize=18, fontweight='bold', loc='left')
        ax_bar.set_xlabel("Relative Importance" if i == len(clusters)-1 else "", fontsize=16)
        ax_bar.set_xlim(0, sub_imp['Relative_Imp'].max() * 1.3)
        ax_bar.tick_params(axis='y', labelsize=18, length=0)
        ax_bar.set_ylabel("")
        
        for s in ['top', 'right']: ax_bar.spines[s].set_visible(False)
        ax_bar.grid(axis='x', linestyle='--', alpha=0.4)

    # --- C. 最左側：Colorbar ---
    fig.canvas.draw()
    pos_top = axes_bee[0].get_position()
    pos_bottom = axes_bee[-1].get_position()
    
    cbar_x = pos_top.x0 - 0.045  
    cbar_y = pos_bottom.y0
    cbar_w = 0.012
    cbar_h = pos_top.y1 - pos_bottom.y0
    
    cbar_ax = fig.add_axes([cbar_x, cbar_y, cbar_w, cbar_h])
    gradient = np.linspace(0, 1, 256).reshape(-1, 1)
    cbar_ax.imshow(gradient, aspect='auto', cmap=cmap, origin='lower')
    cbar_ax.set_xticks([]); cbar_ax.set_yticks([])
    for spine in cbar_ax.spines.values(): spine.set_visible(False)
    
    cbar_ax.text(0.5, -0.02, "Low", transform=cbar_ax.transAxes, ha='center', va='top', fontsize=14)
    cbar_ax.text(0.5, 1.02, "High", transform=cbar_ax.transAxes, ha='center', va='bottom', fontsize=14)
    cbar_ax.set_ylabel("Feature value", fontsize=16, labelpad=-65, fontweight='bold', rotation=90)
    cbar_ax.yaxis.set_label_position("left")

    suffix = "_SST" if "SST" in beeswarm_csv_path else ""
    save_path = os.path.join(plot_dir, f"SHAP_Final_Paper_Layout{suffix}_Density.jpg") # 統一存為 JPG
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 論文版佈局總圖表已保存: {save_path}")

# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    if os.path.exists(beeswarm_csv_path):
        print(f"讀取數據: {beeswarm_csv_path}")
        df_bee = pd.read_csv(beeswarm_csv_path)
        
        # 預處理：篩選 Buffer = 3km
        df_bee = df_bee[df_bee['Buffer_km'] == 3].copy()
        
        # 映射與清洗
        df_bee['Category'] = df_bee['Target_Metric'].map(CATEGORY_MAP)
        df_bee['Feature'] = df_bee['Feature'].apply(clean_feature_names)
        
        # --- 全局歸一化計算 ---
        print("執行全局 SHAP 歸一化...")
        df_bee['Abs_Max_Per_Metric'] = df_bee.groupby('Target_Metric')['SHAP_Value'].transform(lambda x: x.abs().max())
        df_bee['SHAP_Norm'] = df_bee.apply(
            lambda row: row['SHAP_Value'] / row['Abs_Max_Per_Metric'] if row['Abs_Max_Per_Metric'] != 0 else 0, axis=1
        )
        
        cmap = get_custom_shap_cmap()

        # 1. 畫 Detailed 圖 (6行佈局，所有 Cluster 合併為一張圖，統一標號 a 到 l)
        plot_cluster_detailed_combined(df_bee, cmap)
        
        # 2. 畫 論文版最終優化總圖 (三行佈局，保持不變)
        plot_beeswarm_and_bar_combined(df_bee, cmap)
        
    else:
        print(f"❌ 找不到文件: {beeswarm_csv_path}")