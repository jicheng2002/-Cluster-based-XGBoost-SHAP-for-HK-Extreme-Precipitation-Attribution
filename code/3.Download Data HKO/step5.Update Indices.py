import os
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# --- 1. 路徑配置 ---
# 存放舊指標文件的根目錄 (裏面有 CRD, PI, Pmx 等子文件夾)
base_index_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Pre_Index"

# 存放新下載的 2023-2025 日數據的文件夾
new_data_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\Daily_Update_2023_2025"

# 定義 9 個指標名稱 (對應子文件夾名)
indices_list = [
    'PI', 'Pmx', 'P5days', 'P95', 'P99',  # Magnitude
    'Days50', 'Days25',                   # Frequency
    'CRD',                                # Duration
    'DatPmx'                              # Timing
]

# --- 2. 核心計算函數 (針對日數據) ---

def calculate_indices_from_daily(df):
    """
    輸入: 包含 Date(index) 和 Value(降水) 的 DataFrame
    輸出: 一個字典 {指標名: Series(index=Year, value=Result)}
    """
    results = {}
    
    # 確保按時間排序
    df = df.sort_index()
    daily_precip = df['Value']
    
    # 1. PI (年平均日降水)
    results['PI'] = daily_precip.resample('YE').mean()
    
    # 2. Pmx (年最大日降水)
    results['Pmx'] = daily_precip.resample('YE').max()
    
    # 3. P5days (最大 5 日降水總和)
    rolling_5 = daily_precip.rolling(window=5, min_periods=5).sum()
    results['P5days'] = rolling_5.resample('YE').max()
    
    # 4. P95, P99 (極端閾值 - 基於有雨日)
    wet_days = daily_precip[daily_precip > 0]
    if not wet_days.empty:
        results['P95'] = wet_days.resample('YE').apply(lambda x: x.quantile(0.95) if not x.empty else np.nan)
        results['P99'] = wet_days.resample('YE').apply(lambda x: x.quantile(0.99) if not x.empty else np.nan)
    else:
        template = daily_precip.resample('YE').mean()
        results['P95'] = template.apply(lambda x: 0)
        results['P99'] = template.apply(lambda x: 0)

    # 5. Frequency (Days50, Days25)
    results['Days50'] = (daily_precip >= 50).resample('YE').sum().astype(int)
    results['Days25'] = (daily_precip >= 25).resample('YE').sum().astype(int)
    
    # 6. CRD (最長連續降水日數)
    is_wet = daily_precip > 0
    wet_groups = (is_wet != is_wet.shift()).cumsum()
    consecutive = is_wet.groupby(wet_groups).cumsum()
    results['CRD'] = consecutive.resample('YE').max()
    
    # 7. DatPmx (最大降水發生的日序)
    def get_day_of_year(x):
        if x.dropna().empty: return np.nan
        return x.idxmax().dayofyear
    results['DatPmx'] = daily_precip.resample('YE').apply(get_day_of_year)
    
    return results

# --- 3. 主處理邏輯 ---

def update_indices():
    print("=== 開始追加 2023-2025 指標數據 ===")
    
    if not os.path.exists(new_data_dir):
        print(f"錯誤：找不到新數據文件夾 {new_data_dir}")
        return

    new_files = [f for f in os.listdir(new_data_dir) if f.endswith('.csv')]
    print(f"找到 {len(new_files)} 個新數據文件待處理...")
    
    updated_count = 0

    for new_file in new_files:
        # 解析站點代碼: HKO_Name... -> HKO
        station_code = new_file.split('_')[0]
        
        # 讀取數據
        try:
            df_new = pd.read_csv(os.path.join(new_data_dir, new_file))
            df_new['Date'] = pd.to_datetime(df_new[['Year', 'Month', 'Day']])
            df_new.set_index('Date', inplace=True)
            
            # 只取 2023-2025
            df_new = df_new[df_new.index.year.isin([2023, 2024, 2025])]
            
            if df_new.empty: continue
            
            # 計算指標
            new_indices = calculate_indices_from_daily(df_new)
            
        except Exception as e:
            print(f"處理失敗 {new_file}: {e}")
            continue
            
        # 遍歷所有指標文件夾 (CRD, PI...)
        file_success = False
        
        for idx_name in indices_list:
            target_dir = os.path.join(base_index_dir, idx_name)
            if not os.path.exists(target_dir): continue
            
            # 尋找目標舊文件: rf_HKO_hourly.csv
            # 註：您的截圖顯示舊文件名是 rf_HKO_hourly.csv，代碼是 rf_ 開頭
            target_filename = f"rf_{station_code}_hourly.csv"
            target_path = os.path.join(target_dir, target_filename)
            
            # 如果找不到完全匹配，嘗試模糊匹配 (有時代碼大小寫不同)
            if not os.path.exists(target_path):
                candidates = [f for f in os.listdir(target_dir) if f"_{station_code}_" in f]
                if candidates:
                    target_path = os.path.join(target_dir, candidates[0])
                else:
                    continue # 該站點沒有舊指標文件，跳過
            
            try:
                # A. 讀取舊數據
                df_old = pd.read_csv(target_path)
                
                # B. 準備新數據
                series = new_indices[idx_name]
                df_append = pd.DataFrame({
                    'Year': series.index.year,
                    idx_name: series.values  # 列名保持與指標名一致 (如 'CRD')
                })
                
                # C. 合併
                # 刪除舊數據中可能已有的 2023-2025 (防止重複)
                df_old = df_old[~df_old['Year'].isin([2023, 2024, 2025])]
                
                # 拼接
                df_final = pd.concat([df_old, df_append], ignore_index=True)
                
                # 排序 & 格式化
                df_final = df_final.sort_values('Year').astype({'Year': int})
                
                # D. 保存覆蓋
                df_final.to_csv(target_path, index=False, float_format='%.4f')
                file_success = True
                
            except Exception as e:
                print(f"  [{station_code}] 更新 {idx_name} 失敗: {e}")
        
        if file_success:
            updated_count += 1
            print(f"已更新站點: {station_code}")

    print("\n" + "="*30)
    print(f"全部完成！共更新了 {updated_count} 個站點的歷史文件。")

if __name__ == "__main__":
    update_indices()