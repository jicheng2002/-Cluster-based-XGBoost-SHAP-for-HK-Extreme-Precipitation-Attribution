import os
import pandas as pd
import numpy as np

# --- 路徑設置 ---
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project\HKO_Official_Met_Data"
sst_file = os.path.join(base_dir, "SST", "WGL_WaglanIsland_SST_Daily_Clean.csv")
output_file = os.path.join(base_dir, "HK_Marine_Variables_1985_2025.csv")

# 設定範圍
START_YEAR = 1985
END_YEAR = 2025

def debug_and_process():
    print(f"=== 開始診斷海溫數據 ===")
    print(f"源文件: {sst_file}")

    # 1. 檢查文件是否存在及大小
    if not os.path.exists(sst_file):
        print("[錯誤] 找不到源文件！請重新運行下載腳本。")
        return
    
    file_size = os.path.getsize(sst_file)
    print(f"文件大小: {file_size} bytes")
    if file_size < 100:
        print("[錯誤] 文件太小，似乎沒有數據。請檢查下載步驟。")
        return

    try:
        # 2. 嘗試讀取數據
        df = pd.read_csv(sst_file)
        print(f"\n[1] 原始數據讀取成功，共 {len(df)} 行")
        print("前5行預覽：")
        print(df.head())
        print("列名:", df.columns.tolist())

        # 檢查關鍵列是否存在
        if 'Year' not in df.columns or 'Value' not in df.columns:
            print("[錯誤] CSV 中缺少 'Year' 或 'Value' 列。請檢查列名。")
            # 嘗試自動修復列名（如果是下載腳本生成的，可能有固定的列順序）
            if len(df.columns) >= 4:
                print("嘗試強制重命名列...")
                df.columns = ['Year', 'Month', 'Day', 'Value'] + list(df.columns[4:])
            else:
                return

        # 3. 數據類型轉換診斷
        # 先備份一下，看看有多少非數字
        non_numeric_years = df[pd.to_numeric(df['Year'], errors='coerce').isna()]
        if not non_numeric_years.empty:
            print(f"\n[警告] 發現 {len(non_numeric_years)} 行年份無法識別（將被刪除）:")
            print(non_numeric_years.head(3))

        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
        df['Value'] = pd.to_numeric(df['Value'], errors='coerce')

        # 4. 去除無效值
        df_clean = df.dropna(subset=['Year', 'Value'])
        print(f"\n[2] 清洗無效值後，剩餘 {len(df_clean)} 行")
        
        if df_clean.empty:
            print("[嚴重錯誤] 清洗後數據為空！可能是 'Year' 或 'Value' 列全是格式錯誤的字符。")
            return

        df_clean['Year'] = df_clean['Year'].astype(int)

        # 5. 篩選年份
        df_filtered = df_clean[(df_clean['Year'] >= START_YEAR) & (df_clean['Year'] <= END_YEAR)]
        print(f"[3] 篩選年份 ({START_YEAR}-{END_YEAR}) 後，剩餘 {len(df_filtered)} 行")

        if df_filtered.empty:
            print(f"[錯誤] 該年份範圍內沒有數據。數據庫中的年份範圍是: {df_clean['Year'].min()} - {df_clean['Year'].max()}")
            return

        # 6. 計算年平均
        df_annual = df_filtered.groupby('Year')['Value'].mean().reset_index()
        df_annual.rename(columns={'Value': 'SST'}, inplace=True)
        print(f"[4] 年平均計算完成，共 {len(df_annual)} 個年份")

        # 7. 合併到完整時間軸 (保留空值)
        full_years = pd.DataFrame({'Year': range(START_YEAR, END_YEAR + 1)})
        df_final = pd.merge(full_years, df_annual, on='Year', how='left')
        
        # 檢查結果
        valid_years = df_final['SST'].notna().sum()
        print(f"\n[5] 最終合併完成。有值的年份: {valid_years}, 空值年份: {len(df_final) - valid_years}")
        
        # 8. 保存
        df_final.to_csv(output_file, index=False)
        print(f"\n成功！文件已保存至: {output_file}")
        print(df_final)

    except Exception as e:
        print(f"[異常] 處理過程中出錯: {e}")

if __name__ == "__main__":
    debug_and_process()