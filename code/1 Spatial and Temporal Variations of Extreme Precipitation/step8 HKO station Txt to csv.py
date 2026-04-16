import pandas as pd
import numpy as np
import os

def process_hko_hourly_txt(file_path, output_path):
    print(f"1. 正在讀取文件: {file_path}")
    
    try:
        # 使用 r'\s+' 作為分隔符，讀取所有文本
        df = pd.read_csv(file_path, sep=r'\s+', header=None, dtype=str)
    except Exception as e:
        print(f"讀取失敗: {e}")
        return

    # --- 數據清洗 ---
    print("2. 正在清洗數據結構...")
    
    # 取前兩列，重命名
    df = df.iloc[:, 0:2]
    df.columns = ['Date_Raw', 'Rainfall_Raw']

    # 轉化為數值，出錯轉為 NaN
    df['Date_Num'] = pd.to_numeric(df['Date_Raw'], errors='coerce')
    df['Rainfall'] = pd.to_numeric(df['Rainfall_Raw'], errors='coerce')

    # 刪除無效行 (如元數據標題行)
    df = df.dropna(subset=['Date_Num'])
    
    # 統一日期格式字符串
    df['Date'] = df['Date_Num'].astype(int).astype(str)

    # --- 核心邏輯：生成 1-24 小時標籤 ---
    print("3. 正在生成並驗證 Hour (1-24)...")
    
    # 1. 統計每天行數
    date_counts = df.groupby('Date').size()
    
    # 2. 找出異常日期 (不是 24 行的)
    abnormal_dates = date_counts[date_counts != 24].index.tolist()
    
    # 3. 分離正常天數
    # 對於正常天數，直接按順序標記 1 到 24
    df_normal = df[~df['Date'].isin(abnormal_dates)].copy()
    df_normal['Hour'] = df_normal.groupby('Date').cumcount() + 1

    # 4. 修復異常天數 (強制補零並標記 1-24)
    if len(abnormal_dates) > 0:
        print(f"   ⚠️ 發現 {len(abnormal_dates)} 個異常日期，正在進行補零修復...")
        fixed_rows = []
        for bad_date in abnormal_dates:
            # 針對每一天，憑空生成 1-24 小時
            for h in range(1, 25):
                fixed_rows.append({
                    'Date': bad_date,
                    'Hour': h,         # 這裡明確寫入 1-24
                    'Rainfall': 0.0    # 數據缺失或異常，設為 0
                })
        df_fixed = pd.DataFrame(fixed_rows)
        # 合併
        final_df = pd.concat([df_normal, df_fixed], ignore_index=True)
    else:
        print("   ✅ 數據完美，無需修復。")
        final_df = df_normal

    # --- 最終格式化 ---
    # 排序：按日期和小時
    final_df = final_df.sort_values(by=['Date', 'Hour'])
    
    # 【關鍵】強制 Hour 列為整數類型 (去除小數點)
    final_df['Hour'] = final_df['Hour'].astype(int)
    
    # 選擇輸出列
    final_df = final_df[['Date', 'Hour', 'Rainfall']]
    
    # 保存
    final_df.to_csv(output_path, index=False)
    print(f"4. 處理完成！已保存至: {output_path}")
    print("\n--- 數據預覽 ---")
    print(final_df.head(5))
    print("...")
    print(final_df.tail(5))

# --- 執行配置 ---
if __name__ == "__main__":
    input_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data\rfhourlyHKO.txt"
    output_file = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data\rf_HKO_hourly.csv"
    
    if os.path.exists(input_file):
        process_hko_hourly_txt(input_file, output_file)
    else:
        print(f"找不到文件: {input_file}")