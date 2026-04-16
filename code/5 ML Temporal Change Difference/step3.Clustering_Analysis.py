import os
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score

# ==========================================
# --- 0. 全局配置 ---
# ==========================================
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
INDICES_DIR = os.path.join(BASE_DIR, "Precipitation", "Pre_Index")
FILTER_DIR = os.path.join(BASE_DIR, "Precipitation", "HKO_Station_Effective")
OUTPUT_CSV_DIR = os.path.join(BASE_DIR, "Analysis_Result", "Regional_Classification", "Period_Comparison")
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)

INDICES = ['PI', 'Pmx', 'P5days', 'P95', 'P99', 'Days50', 'Days25', 'CRD', 'DatPmx']
PERIODS = [("Period1", 1985, 2004), ("Period2", 2005, 2025)]

# ==========================================
# --- 1. 輔助函數 ---
# ==========================================
def get_station_code(filename):
    match = re.search(r'rf_([A-Z0-9]+)_hourly\.csv', filename, re.IGNORECASE)
    if match: return match.group(1).upper()
    match_backup = re.search(r'(?:rf_?|rfhourly)?([A-Z0-9]{2,4})\.csv', filename, re.IGNORECASE)
    if match_backup: return match_backup.group(1).upper()
    return None

def calculate_c_index(dist_matrix_square, dist_matrix_condensed_sorted, labels):
    n_points = len(labels)
    if n_points < 2: return np.nan
    S_w, n_w = 0.0, 0
    for i in range(n_points):
        for j in range(i + 1, n_points):
            if labels[i] == labels[j]:
                S_w += dist_matrix_square[i, j]
                n_w += 1
    if n_w == 0: return np.nan
    S_min = np.sum(dist_matrix_condensed_sorted[:n_w])
    S_max = np.sum(dist_matrix_condensed_sorted[-n_w:])
    if S_max == S_min: return np.nan
    return (S_w - S_min) / (S_max - S_min)

# ==========================================
# --- 2. 核心聚類功能 ---
# ==========================================
def perform_clustering(period_name, start, end, whitelist, k_clusters=3):
    print(f"\n=== Clustering Analysis for {period_name} ({start}-{end}) ===")
    station_avg = {}
    for idx in INDICES:
        folder = os.path.join(INDICES_DIR, idx)
        if not os.path.exists(folder): continue
        for f in os.listdir(folder):
            code = get_station_code(f)
            if code and code in whitelist:
                try:
                    df = pd.read_csv(os.path.join(folder, f))
                    if 'Year' in df.columns and idx in df.columns:
                        df_period = df[(df['Year'] >= start) & (df['Year'] <= end)]
                        if not df_period.empty:
                            val = df_period[idx].mean()
                            if not np.isnan(val):
                                if code not in station_avg: station_avg[code] = {}
                                station_avg[code][idx] = val
                except Exception: pass

    df_agg = pd.DataFrame.from_dict(station_avg, orient='index')
    df_agg.index.name = 'Station_Code'
    df_agg = df_agg.reset_index()
    df_agg.dropna(subset=INDICES, inplace=True)

    print(f" -> Valid stations: {len(df_agg)}")
    if len(df_agg) < k_clusters: return None

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df_agg[INDICES].values)
    
    pca = PCA(n_components=0.95)
    data_pca = pca.fit_transform(data_scaled)
    
    linkage_matrix = linkage(data_pca, method='ward')
    initial_labels = fcluster(linkage_matrix, k_clusters, criterion='maxclust')
    
    df_temp = pd.DataFrame(data_scaled)
    df_temp['Init_Cluster'] = initial_labels
    cluster_scores = df_temp.groupby('Init_Cluster').mean().sum(axis=1)
    
    sorted_order = cluster_scores.sort_values().index.tolist()
    mapping = {old: new for new, old in enumerate(sorted_order, 1)}
    
    final_labels = np.array([mapping[l] for l in initial_labels])
    df_agg['Cluster'] = final_labels
    
    dist_sq = squareform(pdist(data_pca))
    c_idx = calculate_c_index(dist_sq, np.sort(pdist(data_pca)), initial_labels)
    sil = silhouette_score(data_pca, initial_labels)
    print(f" -> Validation: C-Index={c_idx:.3f}, Silhouette={sil:.3f}")
    
    result_df = df_agg[['Station_Code', 'Cluster']].copy()
    csv_path = os.path.join(OUTPUT_CSV_DIR, f"Cluster_{period_name}_{start}_{end}.csv")
    result_df.to_csv(csv_path, index=False)
    print(f" -> Saved to: {csv_path}")
    return result_df

if __name__ == "__main__":
    target_stations_set = set()
    if os.path.exists(FILTER_DIR):
        for f in os.listdir(FILTER_DIR):
            c = get_station_code(f)
            if c: target_stations_set.add(c)
    else:
        print(f"[Error] Filter dir not found: {FILTER_DIR}"); exit()

    for p_name, start_yr, end_yr in PERIODS:
        perform_clustering(p_name, start_yr, end_yr, target_stations_set)
    print("\n✅ Clustering Finished.")