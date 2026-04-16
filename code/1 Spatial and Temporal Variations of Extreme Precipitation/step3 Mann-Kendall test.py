import os
import pandas as pd
import pymannkendall as mk

def analyze_precipitation_trends(indices_base_path, trend_output_path):
    """
    對多個站點的 9 個降水指數執行 Mann-Kendall 趨勢檢驗。
    只輸出趨勢分析結果，不包含突變點分析。
    """
    # 1. 定義要分析的 9 個指數
    indices = [
        'PI', 'Pmx', 'P5days', 'P95', 'P99',  # 強度
        'Days50', 'Days25',                   # 頻率
        'CRD',                                # 持續時間
        'DatPmx'                              # 時間點
    ]
    
    # 2. 建立輸出資料夾
    os.makedirs(trend_output_path, exist_ok=True)
    print(f"趨勢分析輸出目錄已準備就緒: '{trend_output_path}'")

    # 3. 遍歷每個指數文件夾
    for index_name in indices:
        index_folder_path = os.path.join(indices_base_path, index_name)
        
        if not os.path.isdir(index_folder_path):
            print(f"警告: 找不到指數文件夾 '{index_name}'，跳過。")
            continue
            
        print(f"\n--- 正在分析指數趨勢: {index_name} ---")
        
        all_station_results = []
        
        # 4. 獲取文件夾內的所有 CSV
        try:
            station_files = [f for f in os.listdir(index_folder_path) if f.endswith('.csv')]
            if not station_files:
                print(f"警告: '{index_folder_path}' 中沒有發現站點數據文件。")
                continue
        except FileNotFoundError:
            print(f"錯誤: 目錄不存在: '{index_folder_path}'")
            continue

        # 5. 處理每個站點文件
        for station_file in station_files:
            station_filepath = os.path.join(index_folder_path, station_file)
            
            try:
                # 讀取 CSV
                df_station = pd.read_csv(station_filepath)
                
                # 檢查該指數的欄位是否存在
                if index_name not in df_station.columns:
                    print(f"警告: {station_file} 中缺少欄位 '{index_name}'，跳過。")
                    continue
                
                # 取出數據並移除空值
                data_series = df_station[index_name].dropna()
                
                # 數據長度檢查 (MK 測試至少需要少量數據，建議 > 10，這裡設寬鬆點 > 3)
                if len(data_series) < 3:
                    print(f"警告: {station_file} 數據量不足，跳過。")
                    continue

                # --- 6. 執行 Mann-Kendall 趨勢檢驗 ---
                mk_result = mk.original_test(data_series)
                
                # 7. 儲存結果
                station_name = station_file.replace('.csv', '')
                all_station_results.append({
                    'Station': station_name,
                    # --- MK Trend 結果 ---
                    'MK_Trend': mk_result.trend,              # increasing, decreasing, no trend
                    'MK_p_value': mk_result.p,                # p值
                    'MK_Z_statistic': mk_result.z,            # Z統計量 (正值上升，負值下降)
                    'MK_Sen_Slope': mk_result.slope,          # Sen's Slope (變化的速率)
                    'MK_Significant_95%': 'Yes' if mk_result.p < 0.05 else 'No' # 是否顯著
                })

            except Exception as e:
                print(f"處理 {station_file} 時發生錯誤: {e}")

        # 8. 將該指數的所有站點結果匯總存檔
        if all_station_results:
            summary_df = pd.DataFrame(all_station_results)
            output_filename = f"Trend_Analysis_{index_name}.csv"
            output_filepath = os.path.join(trend_output_path, output_filename)
            
            # float_format 控制小數點位數，讓 CSV 更整潔
            summary_df.to_csv(output_filepath, index=False, float_format='%.6f')
            print(f"成功保存 {index_name} 的分析結果至 {output_filename}")

    print("\n" + "="*40)
    print("所有趨勢分析已完成！")
    print(f"結果保存在: {trend_output_path}")
    print("="*40)


# --- 執行入口 ---
if __name__ == "__main__":
    # 1. 來源路徑 (存放 9 個指數文件夾的地方)
    indices_source_directory = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"

    # 2. 輸出路徑 (只存放 MK 趨勢分析結果)
    trend_results_directory = r"D:\A-Projects\Extreme Precipitation HK Project\Analysis_Result\Trend_Analysis"
    
    # 執行主函數
    analyze_precipitation_trends(indices_source_directory, trend_results_directory)