import pandas as pd
import os
import re

def filter_effective_stations(full_station_file, data_folder_to_check, output_file):
    print("開始篩選有效站點...")

    # --- 1. 讀取 88 個站點的總表 ---
    try:
        df_full = pd.read_csv(full_station_file)
        print(f"已載入站點總表，共有 {len(df_full)} 個站點記錄。")
    except Exception as e:
        print(f"錯誤：無法讀取站點總表: {e}")
        return

    # 自動偵測站點代碼的欄位名稱
    station_col = None
    possible_cols = ['Station_Code', 'Station_Co', 'Code', 'STN_CODE', 'Station_Na'] 
    for col in df_full.columns:
        if any(col.lower() == p_col.lower() for p_col in possible_cols):
            if col.lower() in ['station_code', 'station_co']:
                station_col = col
                break
            if station_col is None:
                station_col = col

    if station_col is None:
        print("錯誤：在總表中找不到代表 '站點代碼' 的欄位。")
        print(f"目前的欄位有: {df_full.columns.tolist()}")
        return
    print(f"偵測到站點代碼欄位為: '{station_col}'")

    # --- 2. 掃描數據文件夾，找出「真正」有數據的站點 ---
    if not os.path.isdir(data_folder_to_check):
        print(f"錯誤：用於檢查的數據文件夾不存在: {data_folder_to_check}")
        return

    valid_stations = set()
    print(f"正在掃描數據文件夾: {data_folder_to_check} ...")
    
    for filename in os.listdir(data_folder_to_check):
        if filename.endswith(".csv"):
            # 匹配 rf_CODE_hourly.csv
            match = re.search(r'rf_([A-Z0-9]+)_hourly\.csv$', filename, re.IGNORECASE)
            
            if match:
                code = match.group(1).upper()
                valid_stations.add(code)

    print(f"在數據文件夾中找到了 {len(valid_stations)} 個有實際數據的站點代碼。")

    # --- 3. 執行篩選 ---
    # 將總表中的站點代碼轉為大寫並去除空格
    df_full['Station_Code_Clean'] = df_full[station_col].astype(str).str.upper().str.strip()
    
    # 獲取總表中所有的站點代碼集合
    full_list_codes = set(df_full['Station_Code_Clean'].unique())

    # 篩選出在 valid_stations 集合中的站點 (交集)
    df_effective = df_full[df_full['Station_Code_Clean'].isin(valid_stations)].copy()
    
    # 移除臨時輔助欄位
    df_effective.drop(columns=['Station_Code_Clean'], inplace=True)

    print(f"篩選完成！從 {len(df_full)} 個原始記錄中篩選出 {len(df_effective)} 個有效站點。")

    # ==========================================
    # [新增功能] 檢查並列出「有數據文件但在總表中缺失」的站點
    # ==========================================
    # 邏輯：數據文件夾中的代碼 (差集) 總表中的代碼
    missing_in_full_list = valid_stations - full_list_codes

    if len(missing_in_full_list) > 0:
        print("\n" + "!"*50)
        print(f"[注意] 發現 {len(missing_in_full_list)} 個站點有數據文件，但不在 full.csv 總表中！")
        print("這些站點已被排除在最終輸出之外（因為缺乏座標/名稱等資訊）。")
        print("缺失的站點代碼如下：")
        print("-" * 30)
        for code in sorted(list(missing_in_full_list)):
            print(f"  {code}")
        print("-" * 30)
        print("!"*50 + "\n")
    else:
        print("\n[完美] 所有數據文件夾中的站點都已包含在總表中，沒有遺漏。\n")

    # --- 4. 導出結果 ---
    try:
        df_effective.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"成功！有效站點列表已保存至: {output_file}")
    except Exception as e:
        print(f"保存 CSV 失敗: {e}")

# ==========================================
# 在此處配置您的路徑
# ==========================================
if __name__ == '__main__':
    # 1. 88個站點的原始總表路徑
    full_list_path = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_a_full.csv"
    
    # 2. 用來驗證站點是否有效的數據文件夾
    check_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index\CRD"

    # 3. 輸出的新 CSV 路徑
    output_path = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\station_table_effective.csv"

    filter_effective_stations(full_list_path, check_folder, output_path)