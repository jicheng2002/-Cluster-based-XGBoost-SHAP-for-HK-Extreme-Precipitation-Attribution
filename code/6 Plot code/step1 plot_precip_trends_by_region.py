import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import numpy as np

def plot_annual_trends_by_region(indices_base_path, cluster_info_path, output_plot_path):
    """
    Plots the annual mean trends for 9 precipitation indices, grouped by region,
    on a single 3x3 figure. Calculates trends based on regional averages.

    Args:
        indices_base_path (str): Path to the 'Precipitation' directory with 9 index subfolders.
        cluster_info_path (str): Path to the 'station_clusters.csv' file.
        output_plot_path (str): Path to save the final 3x3 plot PNG.
    """
    # --- FONT AND SIZE SETTINGS ---
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 22 # Smaller size for 3x3 grid
    # --- END OF FONT SETTINGS ---

    print("Starting annual trend plot generation...")

    # 1. Define indices and their plot titles/labels
    indices = {
        'PI': 'Mean Precip. Intensity (PI)',
        'Pmx': 'Max 1-day Precip. (Pmx)',
        'P5days': 'Max 5-day Precip. (P5days)',
        'P95': '95th Percentile Precip. (P95)',
        'P99': '99th Percentile Precip. (P99)',
        'Days50': 'Torrential Rain Days (Days50)',
        'Days25': 'Heavy Rain Days (Days25)',
        'CRD': 'Consecutive Rainfall Days (CRD)',
        'DatPmx': 'Date of Max Precip. (DatPmx)'
    }
    
    # Helper to get station code
    def get_station_code(filename):
        match = re.search(r'(?i)(?:rf_?|rfhourly)([A-Z0-9]{2,4})', filename)
        if match:
            return match.group(1).upper()
        return None

# --- START OF FIX ---

    # 2. Load and Aggregate All Yearly Index Data
    print("Loading and aggregating all yearly index data...")
    try:
        df_clusters = pd.read_csv(cluster_info_path)
        df_clusters['Station_Code'] = df_clusters['Station_Code'].astype(str)
    except FileNotFoundError:
        print(f"Error: Cluster file not found at '{cluster_info_path}'. Aborting.")
        return

    all_index_dfs = [] # This list will hold 9 DataFrames (one for each index)

    for index_name in indices.keys():
        index_folder = os.path.join(indices_base_path, index_name)
        if not os.path.isdir(index_folder):
            print(f"Warning: Folder for index '{index_name}' not found. Skipping.")
            continue
            
        print(f"  Aggregating data for index: {index_name}")
        station_data_for_this_index = [] # Temp list for this index's station files
            
        for station_file in os.listdir(index_folder):
            if not station_file.endswith('.csv'): continue
            station_code = get_station_code(station_file)
            if not station_code: continue
            
            try:
                file_path = os.path.join(index_folder, station_file)
                df_year = pd.read_csv(file_path)
                df_year['Station_Code'] = station_code
                
                # Check if required columns exist
                if 'Year' in df_year.columns and index_name in df_year.columns:
                    # Select only the necessary columns
                    station_data_for_this_index.append(df_year[['Station_Code', 'Year', index_name]])
                else:
                    print(f"    Warning: Skipping {station_file}, missing 'Year' or '{index_name}' column.")
            except Exception as e:
                print(f"    Error processing {station_file} for {index_name}: {e}")
        
        # Now, CONCAT all station data for THIS ONE index
        if station_data_for_this_index:
            df_index_combined = pd.concat(station_data_for_this_index, ignore_index=True)
            all_index_dfs.append(df_index_combined)
        else:
            print(f"  No data loaded for index: {index_name}")

    if not all_index_dfs:
        print("Error: No index data was loaded at all. Aborting.")
        return
        
    # Now, MERGE the 9 combined DataFrames (PI, Pmx, P5days, etc.)
    print("Merging all aggregated index DataFrames...")
    
    # Start with the first DataFrame in the list
    df_all_indices = all_index_dfs[0]
    
    # Loop through the rest of the DataFrames and merge them
    for df_next in all_index_dfs[1:]:
        df_all_indices = pd.merge(
            df_all_indices, 
            df_next, 
            on=['Station_Code', 'Year'], 
            how='outer'
        )
    
    print("Data merging complete.")
    
    # --- END OF FIX ---

    # 3. Merge with Cluster Info 
    df_merged = pd.merge(df_all_indices, df_clusters, on='Station_Code')
    df_merged.rename(columns={'Cluster': 'Region'}, inplace=True)

    # 4. Calculate Regional Averages
    df_annual_regional_avg = df_merged.groupby(['Region', 'Year']).mean(numeric_only=True).reset_index()
    print("Calculated annual regional averages.")

    # 5. Create 3x3 Plot
    fig, axes = plt.subplots(3, 3, figsize=(20, 17)) # 3x3 grid
    axes_flat = axes.flatten()
    
    # === 這裡是你要求的顏色修改 ===
    # 聚類 1: 淺藍色 (skyblue), 聚類 2: 中藍色 (royalblue), 聚類 3: 深藍色 (navy)
    colors = {1: 'skyblue', 2: 'royalblue', 3: 'navy'} 
    # ==============================
    
    for i, (index_name, plot_title) in enumerate(indices.items()):
        ax = axes_flat[i]
        print(f"Plotting for index: {index_name}")
        
        legend_handles = []
        
        for region in [1, 2, 3]:
            df_plot = df_annual_regional_avg[df_annual_regional_avg['Region'] == region].dropna(subset=[index_name, 'Year'])
            
            if df_plot.empty:
                print(f"  No data for Region {region} for index {index_name}")
                continue
                
            # Plot scatter of regional average
            ax.scatter(df_plot['Year'], df_plot[index_name], color=colors[region], alpha=0.6, s=15) # 稍微調高了 alpha 值讓淺色更明顯
            
            # Calculate linear regression
            x_data = df_plot['Year']
            y_data = df_plot[index_name]
            
            # Ensure at least 2 data points to calculate trend
            if len(x_data) > 1:
                try:
                    lin_reg = stats.linregress(x_data, y_data)
                    slope, intercept, r_val, p_val = lin_reg.slope, lin_reg.intercept, lin_reg.rvalue, lin_reg.pvalue
                    
                    # Plot regression line
                    x_trend = np.array([df_plot['Year'].min(), df_plot['Year'].max()])
                    y_trend = slope * x_trend + intercept
                    line, = ax.plot(x_trend, y_trend, color=colors[region], linestyle='--', 
                                    label=f'Region {region} (Slope={slope:.2f}, p={p_val:.3f})')
                    legend_handles.append(line)
                except Exception as e:
                    print(f"  Could not calculate trend for Region {region}, index {index_name}: {e}")
                    # Plot just a flat line if trend fails
                    line, = ax.plot(df_plot['Year'], df_plot[index_name].mean(), color=colors[region], linestyle=':',
                                    label=f'Region {region} (Trend Failed)')
                    legend_handles.append(line)

        # Set labels and grid
        ax.set_xlabel('Year')
        ax.set_ylabel(index_name)
        ax.legend(handles=legend_handles, fontsize=18, frameon=False)
        ax.grid(False)
        
        # --- 強制設置 X 軸刻度 ---
        ax.set_xlim(1985, 2026) # 設置 X 軸的顯示範圍
        # 設置想要顯示的刻度：起始年、結束年，中間可以再加幾個整數年份
        ax.set_xticks([1985, 1995, 2005, 2015, 2025]) 
        # ------------------------

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # 6. Save Plot
    try:
        plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
        print(f"\nSuccessfully saved annual trend plot to: {output_plot_path}")
    except Exception as e:
        print(f"Error saving the final plot: {e}")
    finally:
        plt.close(fig)

# --- How to use ---
if __name__ == "__main__":
    # 1. Base path to the 'Precipitation' directory (contains the 9 index folders)
    indices_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"
    
    # 2. Path to the cluster assignment file
    cluster_file = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Regional_Classification\station_clusters.csv"

    # 3. Path for the final output plot
    output_plot_file = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Plots\Annual_Precipitation_Indices_Trends.jpg"
    
    # Check paths
    if not os.path.exists(indices_dir) or not os.path.exists(cluster_file):
        print("Error: Input data paths not found. Please check 'indices_dir' and 'cluster_file' paths.")
    else:
        plot_annual_trends_by_region(indices_dir, cluster_file, output_plot_file)