import os
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns 
from matplotlib.lines import Line2D 

def plot_index_boxplots_by_cluster(
    cluster_file_path,
    station_id_field,
    indices_base_path,
    output_figure_path,
    common_start_year=None,
    common_end_year=None
):
    print("Starting box plot generation...")

    # --- START OF FONT SETTINGS (Seaborn Way) ---
    sns.set_theme(
        style="whitegrid",
        font='serif', 
        rc={ 
            'font.serif': ['Times New Roman'], 
            'font.size': 18,                  
            'axes.labelsize': 16,             
            'xtick.labelsize': 14,            
            'ytick.labelsize': 14,            
            'axes.titlesize': 18,             
            'figure.titlesize': 20            
        }
    )
    # --- END OF FONT SETTINGS ---

    # --- 1. Load Cluster Assignments ---
    try:
        df_clusters = pd.read_csv(cluster_file_path)
        if station_id_field not in df_clusters.columns or 'Cluster' not in df_clusters.columns:
            raise ValueError(f"Cluster file must contain '{station_id_field}' and 'Cluster' columns.")
        print(f"Loaded cluster assignments for {len(df_clusters)} stations.")
    except Exception as e:
        print(f"Error loading cluster file '{cluster_file_path}': {e}")
        return

    # --- 2. Load Yearly Index Data ---
    indices = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
    all_yearly_data = []

    def get_station_code(filename): 
        match = re.search(r'(?i)(?:rf_?|rfhourly)([A-Z0-9]{2,4})', filename)
        if match: return match.group(1).upper()
        parts = filename.split('_')
        if len(parts) > 1: return parts[0].upper()
        return None

    print("Loading yearly index data...")
    for index_name in indices:
        index_folder_path = os.path.join(indices_base_path, index_name)
        if not os.path.isdir(index_folder_path): continue
        try:
            station_files = [f for f in os.listdir(index_folder_path) if f.endswith('.csv')]
            for station_file in station_files:
                station_code = get_station_code(station_file)
                if not station_code: continue
                station_filepath = os.path.join(index_folder_path, station_file)
                try:
                    df_station_yearly = pd.read_csv(station_filepath)
                    if 'Year' in df_station_yearly.columns and index_name in df_station_yearly.columns:
                        if common_start_year:
                            df_station_yearly = df_station_yearly[df_station_yearly['Year'] >= common_start_year]
                        if common_end_year:
                             df_station_yearly = df_station_yearly[df_station_yearly['Year'] <= common_end_year]
                        df_temp = df_station_yearly[['Year', index_name]].copy()
                        df_temp.rename(columns={index_name: 'Value'}, inplace=True)
                        df_temp[station_id_field] = station_code
                        df_temp['Index_Name'] = index_name
                        all_yearly_data.append(df_temp)
                except Exception as e: 
                    pass # 忽略個別文件讀取錯誤以保持終端整潔
        except Exception as e: 
            print(f"Error accessing folder '{index_folder_path}': {e}")

    if not all_yearly_data:
        print("Error: No yearly data loaded.")
        return

    df_all_data = pd.concat(all_yearly_data, ignore_index=True)
    print(f"Loaded {len(df_all_data)} records.")

    # --- 3. Merge Cluster Labels ---
    df_merged = pd.merge(df_all_data, df_clusters, on=station_id_field, how='inner')
    num_stations_in_plot = df_merged[station_id_field].nunique()
    print(f"Data merged. Plots based on {num_stations_in_plot} stations.")
    unique_clusters_in_data = sorted(df_merged['Cluster'].unique())
    if len(unique_clusters_in_data) < df_clusters['Cluster'].nunique():
        print("Warning: Some clusters might have no data.")

    # --- 4. Generate Box Plots ---
    print("Generating box plots...")
    fig, axes = plt.subplots(3, 3, figsize=(16, 16))
    axes = axes.flatten()

    # === 【顏色修改】學術漸變藍色 (Region 1=淺藍, 2=中藍, 3=深藍) ===
    cluster_palette = ['#C6DBEF', '#4292C6', '#08306B']
    # ==============================================================

    for i, index_name in enumerate(indices):
        ax = axes[i]
        data_subset = df_merged[df_merged['Index_Name'] == index_name]

        if data_subset.empty:
            ax.set_title(f"{index_name}\n(No Data)")
            ax.set_xticks([]); ax.set_yticks([])
            continue

        sns.boxplot(
            x='Cluster',
            y='Value',
            data=data_subset,
            ax=ax,
            order=unique_clusters_in_data, 
            palette=cluster_palette, # 應用新的漸變藍色
            showfliers=True, 
            flierprops=dict(marker='d', markersize=4, markerfacecolor='gray', markeredgecolor='none'), # 將離群點改為不顯眼的灰色菱形
            hue='Cluster',  
            legend=False,   
            width=0.5,
            linewidth=1.2
        )

        # --- 【新增】左上角標註 a 到 i，與主標題同列 ---
        letter = chr(97 + i) # 'a', 'b', 'c'...
        ax.set_title(letter, loc='left', fontsize=20, fontweight='bold')
        ax.set_title(index_name, loc='center', fontsize=18, fontweight='bold')

        ax.set_xlabel("") # 移除統一的 "Cluster" 標籤，讓圖表更乾淨
        ax.set_ylabel("Value") 

        # 將所有四個邊框設置為黑色並加粗
        for spine in ax.spines.values():
            spine.set_edgecolor('black') 
            spine.set_linewidth(1.2)       

        # 確保刻度和刻度標籤也是黑色
        ax.tick_params(colors='black')
        
        # 僅保留 Y 軸的網格線，視覺更乾淨
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.grid(axis='x', visible=False) 

        n_obs = data_subset.groupby('Cluster')['Value'].size().to_dict()
        
        # 【修改】將 Cluster 改為 Region 以統一命名
        ax.set_xticklabels([f'Region {cluster}\n(n={n_obs.get(cluster, 0)})' for cluster in unique_clusters_in_data])

    # Hide extra axes
    for j in range(len(indices), len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout(pad=2.0)

    # --- 5. Save Figure ---
    try:
        os.makedirs(os.path.dirname(output_figure_path), exist_ok=True)
        # 改存為 JPG 格式，方便插入 Word 報告
        output_figure_path = output_figure_path.replace('.png', '.jpg')
        plt.savefig(output_figure_path, dpi=300, bbox_inches='tight')
        print(f"Box plot figure saved successfully to: {output_figure_path}")
    except Exception as e:
        print(f"Error saving figure: {e}")

    plt.close(fig)
    print("Box plot generation finished.")

if __name__ == "__main__":
    cluster_csv = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Regional_Classification\station_clusters.csv"
    station_id_col = "Station_Code"
    indices_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"
    output_png = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Indices_Boxplots_by_Cluster.png"
    start_year = 1985
    end_year = 2025

    plot_index_boxplots_by_cluster(
        cluster_csv,
        station_id_col,
        indices_dir,
        output_png,
        common_start_year=start_year,
        common_end_year=end_year
    )