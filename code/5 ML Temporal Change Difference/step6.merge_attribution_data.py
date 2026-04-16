import os
import pandas as pd

# ==========================================
# 1. 路徑配置 (針對 Temporal 分析結果)
# ==========================================
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
# 注意：這裡對應的是 Temporal 的文件夾
work_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_Temporal")

# 輸入文件路徑
# 假設 With_SST 跑出来的文件名帶有 _SST 後綴，Without_SST 則沒有
path_with_sst = os.path.join(work_dir, "With_SST", "Summary_Attribution_Temporal_SST.csv")
path_no_sst = os.path.join(work_dir, "Without_SST", "Summary_Attribution_Temporal.csv")

# 輸出文件路徑 (保存到 Temporal 父目錄下，命名為 Final 或 Merged)
output_path = os.path.join(work_dir, "Summary_Attribution_Temporal_Final.csv")

# ==========================================
# 2. 執行處理
# ==========================================
def merge_temporal_attribution_files():
    print(">>> 正在開始合併 [分時間段 Temporal] 數據...")

    # 1. 檢查並讀取數據
    if not os.path.exists(path_with_sst) or not os.path.exists(path_no_sst):
        print(f"❌ 錯誤：找不到輸入文件。請檢查以下路徑是否正確：")
        print(f"   1. With SST:    {path_with_sst}")
        print(f"   2. Without SST: {path_no_sst}")
        return

    df_sst_source = pd.read_csv(path_with_sst)
    df_no_sst_source = pd.read_csv(path_no_sst)

    print(f" -> 讀取 'With SST' 文件: {len(df_sst_source)} 行")
    print(f" -> 讀取 'Without SST' 文件: {len(df_no_sst_source)} 行")

    # 2. 提取 SST 行
    # 邏輯：在 With_SST 數據中，找出所有 Feature 為 SST 的行
    # 注意：在 Temporal 模式下，這會包含不同 Period 的 SST 數據
    df_sst_rows = df_sst_source[df_sst_source['Feature'] == 'SST'].copy()
    
    sst_count = len(df_sst_rows)
    print(f" -> 從中提取 SST 行數: {sst_count} 行")
    
    if sst_count > 0:
        # 顯示一下提取到的 SST 涵蓋了哪些時期，以確保數據正確
        periods = df_sst_rows['Period'].unique()
        print(f"    (包含時期: {', '.join(map(str, periods))})")
    else:
        print("⚠️ 警告：沒有提取到任何 SST 行，請檢查源文件特徵名稱是否為 'SST'")

    # 3. 提取非 SST 文件的所有行 (作為基礎)
    df_base = df_no_sst_source.copy()

    # 4. 合併
    # 將 SST 行追加到 Base 行後面
    df_final = pd.concat([df_base, df_sst_rows], ignore_index=True)

    # 5. 驗證與保存
    final_count = len(df_final)
    expected_count = len(df_base) + sst_count
    
    print(f" -> 合併後總行數: {final_count} 行")

    if final_count == expected_count:
        print(f"✅ 驗證通過 (預期 {expected_count} == 實際 {final_count})")
    else:
        print(f"⚠️ 警告：行數不匹配！預期 {expected_count}，但實際是 {final_count}")

    # 保存
    df_final.to_csv(output_path, index=False)
    print(f"\n✅ 合併完成！新文件已保存至:\n{output_path}")

if __name__ == "__main__":
    merge_temporal_attribution_files()