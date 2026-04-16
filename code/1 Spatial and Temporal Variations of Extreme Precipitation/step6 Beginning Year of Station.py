import os
import pandas as pd
import shutil
import numpy as np # 引入 numpy 處理 NaN

def copy_early_stations(source_folder, dest_folder):
    """
    掃描 source_folder 中的 CSV，
    忽略 'nah' 或無效日期，若有效數據包含 2001 年之前的年份，
    則將該文件複製到 dest_folder。
    """
    
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
        print(f"Created destination folder: {dest_folder}")
    else:
        print(f"Destination folder exists: {dest_folder}")

    files = [f for f in os.listdir(source_folder) if f.endswith('.csv')]
    print(f"Found {len(files)} CSV files. Checking dates...\n")

    copied_count = 0
    skipped_count = 0
    error_count = 0

    for filename in files:
        source_path = os.path.join(source_folder, filename)
        dest_path = os.path.join(dest_folder, filename)

        try:
            # 1. 先讀前幾行確認欄位名稱 (避免讀取整個大文件來找欄位)
            df_preview = pd.read_csv(source_path, nrows=5)
            
            date_col = None
            for col in df_preview.columns:
                if 'date' in col.lower() or 'time' in col.lower(): # 增加 'time' 關鍵字以防萬一
                    date_col = col
                    break
            
            if date_col:
                # 2. 讀取日期欄位
                # low_memory=False 避免混合類型警告
                df = pd.read_csv(source_path, usecols=[date_col], low_memory=False)
                
                # ==========================================================
                # [核心修改] 強制日期轉換，過濾垃圾數據 (nah, -, 空白等)
                # ==========================================================
                # errors='coerce' 是關鍵：遇到無法解析的字串(如 "nah")，它會直接變成 NaT (空值)
                df['dt_obj'] = pd.to_datetime(df[date_col], errors='coerce')

                # 刪除轉換結果為 NaT (無效日期) 的行
                df_clean = df.dropna(subset=['dt_obj'])

                if not df_clean.empty:
                    # 提取年份
                    min_year = df_clean['dt_obj'].dt.year.min()

                    # 3. 判斷年份
                    if min_year < 2001:
                        shutil.copy2(source_path, dest_path)
                        print(f"[COPY] {filename} (Start Year: {int(min_year)})")
                        copied_count += 1
                    else:
                        # print(f"[SKIP] {filename} (Start Year: {int(min_year)})") 
                        skipped_count += 1
                else:
                    # 如果整個文件都是 "nah" 或無效數據
                    print(f"[WARN] {filename} - Data contained only invalid dates (e.g. 'nah').")
                    error_count += 1
            else:
                print(f"[WARN] {filename} - 'Date' column not found.")
                error_count += 1

        except Exception as e:
            print(f"[ERROR] Failed to process {filename}: {e}")
            error_count += 1

    print("\n" + "="*40)
    print("Processing Complete!")
    print(f"Files Copied:  {copied_count}")
    print(f"Files Skipped: {skipped_count} (Started 2001 or later)")
    print(f"Errors/Empty:  {error_count} (No valid dates found)")
    print("="*40)
    print(f"Files are saved to: {dest_folder}")

if __name__ == "__main__":
    SOURCE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data-CSV"
    DEST_DIR = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO_Station_Effective"
    
    copy_early_stations(SOURCE_DIR, DEST_DIR)