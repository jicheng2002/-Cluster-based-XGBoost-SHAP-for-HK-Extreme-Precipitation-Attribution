import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import re
import cartopy.crs as ccrs 
import cartopy.io.shapereader as shpreader 
import cartopy.feature as cfeature 

# 設置字體
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 16


### Helper function to plot clusters on the SHP basemap ###
def plot_cluster_map(cluster_results_path, station_info_path, shapefile_path, output_plot_path, k_clusters):
    """
    Plots the station clusters on the HKSAR shapefile basemap.
    Uses the EPSG:3857 reprojection fix from our previous discussion.
    """
    print("Generating cluster map visualization...")
    
    try:
        # 1. Load data
        df_clusters = pd.read_csv(cluster_results_path)
        df_locations = pd.read_csv(station_info_path)
        
        # 2. Merge to get Lat/Lon for each cluster
        df_map = pd.merge(df_clusters, df_locations, on='Station_Code', how='left')
        df_map.dropna(subset=['Latitude', 'Longitude'], inplace=True)
        
        if df_map.empty:
            print("Warning: Could not merge cluster results with station locations. Skipping map plot.")
            return

        # 3. Define CRS
        shp_original_crs = ccrs.epsg(3857)
        map_projection = ccrs.PlateCarree() 
        
        # 4. Load SHP feature
        shp_reader = shpreader.Reader(shapefile_path)
        land_geometries = list(shp_reader.geometries())
        land_feature = cfeature.ShapelyFeature(land_geometries,
                                                 shp_original_crs,
                                                 edgecolor='black',
                                                 facecolor='gainsboro',
                                                 linewidth=1.0)
        
        # 5. Create Plot
        fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': map_projection})
        
        extent = [113.8, 114.5, 22.15, 22.6]
        ax.set_extent(extent)
        
        # Add features
        ax.set_facecolor('lightblue') 
        ax.add_feature(land_feature, zorder=2) 
        
        gl = ax.gridlines(crs=map_projection, draw_labels=True,
                          linewidth=0.5, color='gray', alpha=0.5, linestyle='--',
                          zorder=3)
        gl.top_labels = False
        gl.right_labels = False

        # 6. Plot station points, colored by cluster
        cmap = plt.get_cmap('Set1', k_clusters) 

        for k in range(1, k_clusters + 1):
            df_k = df_map[df_map['Cluster'] == k]
            if not df_k.empty:
                ax.scatter(df_k['Longitude'], df_k['Latitude'], 
                           c=[cmap(k-1)], 
                           label=f'Cluster {k}', 
                           s=100, 
                           edgecolor='black',
                           transform=map_projection, 
                           zorder=5)

        # 7. Add Legend and Title
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=k_clusters, frameon=False)
        ax.set_title(f'Station Regional Classification (k={k_clusters})', pad=15)
        
        plt.tight_layout()
        plt.savefig(output_plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Cluster map saved successfully to: {output_plot_path}")

    except FileNotFoundError as fnf_error:
        print(f"Error plotting map: File not found. {fnf_error}")
    except Exception as e:
        print(f"An error occurred while generating the cluster map: {e}")


def calculate_c_index(dist_matrix_square, dist_matrix_condensed_sorted, labels):
    n_points = len(labels)
    S_w = 0.0
    n_w = 0 
    for i in range(n_points):
        for j in range(i + 1, n_points):
            if labels[i] == labels[j]:
                S_w += dist_matrix_square[i, j]
                n_w += 1
    if n_w == 0:
        return np.nan
    S_min = np.sum(dist_matrix_condensed_sorted[:n_w])
    S_max = np.sum(dist_matrix_condensed_sorted[-n_w:])
    if S_max == S_min:
        return np.nan
    c_index = (S_w - S_min) / (S_max - S_min)
    return c_index


def perform_station_clustering(
    indices_base_path, 
    output_path, 
    station_info_path, 
    shapefile_path,    
    k_to_save=3, 
    max_k_to_test=8
):
    print("Starting Regional Distribution Classification...")

    # 1. Define all nine indices to load
    indices = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
    station_avg_data = {} 

    def get_station_code(filename):
        match = re.search(r'(?i)(?:rf_?|rfhourly)([A-Z0-9]{2,4})', filename)
        if match:
            return match.group(1).upper()
        return None

    # 2. Load and Aggregate Data
    print("Loading and aggregating index data for each station...")
    for index_name in indices:
        index_folder_path = os.path.join(indices_base_path, index_name)
        if not os.path.isdir(index_folder_path):
            continue
        try:
            station_files = [f for f in os.listdir(index_folder_path) if f.endswith('.csv')]
            for station_file in station_files:
                station_code = get_station_code(station_file)
                if not station_code:
                    continue
                station_filepath = os.path.join(index_folder_path, station_file)
                try:
                    df_station_index = pd.read_csv(station_filepath)
                    mean_value = df_station_index[index_name].mean()
                    if station_code not in station_avg_data:
                        station_avg_data[station_code] = {}
                    station_avg_data[station_code][index_name] = mean_value
                except Exception as e:
                    pass
        except FileNotFoundError:
             continue

    # Convert the aggregated data into a DataFrame
    df_agg = pd.DataFrame.from_dict(station_avg_data, orient='index')
    df_agg = df_agg.reset_index().rename(columns={'index': 'Station_Code'})
    
    if df_agg.empty or len(df_agg.columns) < len(indices) + 1:
         print("Error: Failed to load sufficient aggregated data. Cannot proceed with clustering.")
         return

    print(f"Aggregated data prepared for {df_agg.shape[0]} stations.")
    
    # Handle missing values
    for index_name in indices:
        if index_name in df_agg.columns:
            df_agg[index_name].fillna(df_agg[index_name].mean(), inplace=True)
            
    station_codes = df_agg['Station_Code']
    available_indices = [col for col in indices if col in df_agg.columns]
    df_numeric = df_agg[available_indices] 

    # 3. Standardize Data
    print("Standardizing data...")
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df_numeric)

    # 4. Apply PCA
    print("Applying Principal Component Analysis (PCA)...")
    pca = PCA()
    pca.fit(data_scaled)
    explained_variance_ratio_cumsum = np.cumsum(pca.explained_variance_ratio_)
    n_components = np.argmax(explained_variance_ratio_cumsum >= 0.95) + 1
    print(f"Selected {n_components} principal components explaining {explained_variance_ratio_cumsum[n_components-1]:.2%} of the variance.")
    pca_final = PCA(n_components=n_components)
    data_pca = pca_final.fit_transform(data_scaled)

    # 5. Perform Hierarchical Clustering
    print("Performing hierarchical clustering (generating linkage matrix)...")
    linkage_matrix = linkage(data_pca, method='ward')

    # 6. Cluster Validation Loop
    print("\n--- Running Cluster Validation ---")
    dist_matrix_condensed = pdist(data_pca)
    dist_matrix_condensed_sorted = np.sort(dist_matrix_condensed)
    dist_matrix_square = squareform(dist_matrix_condensed)
    validation_results = []
    for k in range(2, max_k_to_test + 1):
        labels = fcluster(linkage_matrix, k, criterion='maxclust')
        c_index = calculate_c_index(dist_matrix_square, dist_matrix_condensed_sorted, labels)
        silhouette = silhouette_score(data_pca, labels)
        min_size = pd.Series(labels).value_counts().min()
        validation_results.append({
            'k': k, 
            'C-Index': c_index, 
            'Silhouette Score': silhouette, 
            'Min Cluster Size': min_size
        })
    df_validation = pd.DataFrame(validation_results).set_index('k')
    print(df_validation.to_string(float_format="%.4f"))

    # ==========================================
    # 7. Determine and Reorder Specific Clusters
    # ==========================================
    print(f"\n--- Assigning and Sorting results for k={k_to_save} ---")
    raw_cluster_labels = fcluster(linkage_matrix, k_to_save, criterion='maxclust')

    # 根據標準化數據的綜合平均值來為聚類排序
    df_cluster_means = pd.DataFrame(data_scaled).groupby(raw_cluster_labels).mean()
    cluster_scores = df_cluster_means.mean(axis=1)
    
    # 根據得分給予排名 (最小給 1，最大給 k_to_save)
    new_labels_mapping = cluster_scores.rank(method='first').astype(int).to_dict()
    
    # 重新映射標籤
    cluster_labels = np.array([new_labels_mapping[label] for label in raw_cluster_labels])
    print(f"Cluster labels successfully reordered: 1 (Lowest Magnitude) to {k_to_save} (Highest Magnitude).")
    # ==========================================

    # 8. Save Results
    print("Saving cluster assignments...")
    df_results = pd.DataFrame({'Station_Code': station_codes, 'Cluster': cluster_labels})
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    try:
        df_results.to_csv(output_path, index=False)
        print(f"Cluster assignments for k={k_to_save} saved successfully to: {output_path}")
    except Exception as e:
         print(f"Error saving results to {output_path}: {e}")

    # 9. (Optional) Visualize Dendrogram
    try:
        print("Generating dendrogram plot...")
        plt.figure(figsize=(15, 7))
        plt.title(f'Hierarchical Clustering Dendrogram (Ward, PCA components) - Showing k={k_to_save}')
        plt.xlabel('Station')
        plt.ylabel('Distance (Ward)')
        
        # 繪製樹狀圖
        ddata = dendrogram(linkage_matrix,
                           leaf_rotation=90.,
                           leaf_font_size=8.,
                           labels=station_codes.tolist(),
                           color_threshold=linkage_matrix[-(k_to_save-1), 2]) 

        dendrogram_output_path = output_path.replace('.csv', '_dendrogram.png')
        plt.tight_layout()
        plt.savefig(dendrogram_output_path, dpi=300)
        plt.close()
        print(f"Dendrogram saved to: {dendrogram_output_path}")
    except Exception as e:
        print(f"Could not generate or save dendrogram plot: {e}")

    ### Generate the cluster map ###
    try:
        map_output_path = output_path.replace('.csv', '_map.png')
        plot_cluster_map(
            cluster_results_path=output_path, 
            station_info_path=station_info_path,
            shapefile_path=shapefile_path,
            output_plot_path=map_output_path,
            k_clusters=k_to_save
        )
    except Exception as e:
        print(f"Could not generate or save cluster map plot: {e}")

    print("Regional classification process finished.")


# --- How to use ---
if __name__ == "__main__":
    indices_source_directory = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"
    cluster_output_file = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Regional_Classification\station_clusters.csv"
    station_info_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
    hksar_shapefile = r"D:\A-Projects\Extreme Precipitation HK Project\HKSAR_boundary\HKSAR.shp"
    
    k_to_save_final = 3 
    max_k_to_test_final = 8
    
    if not os.path.exists(station_info_file):
        print(f"CRITICAL ERROR: Station info file for mapping not found at '{station_info_file}'.")
    elif not os.path.exists(hksar_shapefile):
        print(f"CRITICAL ERROR: HKSAR.shp for mapping not found at '{hksar_shapefile}'.")
    else:
        perform_station_clustering(
            indices_source_directory, 
            cluster_output_file, 
            station_info_path=station_info_file,     
            shapefile_path=hksar_shapefile,      
            k_to_save=k_to_save_final,
            max_k_to_test=max_k_to_test_final
        )