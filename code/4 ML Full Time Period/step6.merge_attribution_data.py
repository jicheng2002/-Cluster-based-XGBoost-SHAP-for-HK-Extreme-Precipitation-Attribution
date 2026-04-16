import os
import pandas as pd

# ==========================================
# 1. 路徑配置
# ==========================================
base_dir = r"D:\A-Projects\Extreme Precipitation HK Project"
work_dir = os.path.join(base_dir, "Analysis_Result", "Feature Imporatnce Results", "XGBoost_SHAP_FullTime")

# 輸入文件路徑 (根據您之前的目錄結構假設)
# 如果您的文件不在這些子文件夾中，請修改這裡
path_with_sst = os.path.join(work_dir, "With_SST", "Summary_Attribution_SST.csv")
path_no_sst = os.path.join(work_dir, "Without_SST", "Summary_Attribution.csv")

# 輸出文件路徑
output_path = os.path.join(work_dir, "Summary_Attribution.csv")

# ==========================================
# 2. 執行處理
# ==========================================
def merge_attribution_files():
    print("正在開始合併數據...")

    # 1. 讀取數據
    if not os.path.exists(path_with_sst) or not os.path.exists(path_no_sst):
        print(f"錯誤：找不到輸入文件。請檢查路徑：\n1. {path_with_sst}\n2. {path_no_sst}")
        return

    df_sst_source = pd.read_csv(path_with_sst)
    df_no_sst_source = pd.read_csv(path_no_sst)

    print(f" -> 讀取 'With SST' 文件: {len(df_sst_source)} 行")
    print(f" -> 讀取 'Without SST' 文件: {len(df_no_sst_source)} 行")

    # 2. 提取 SST 行
    # 在 With_SST 文件中，只保留 Feature 為 'SST' 的行
    df_sst_rows = df_sst_source[df_sst_source['Feature'] == 'SST'].copy()
    print(f" -> 從中提取 SST 行數: {len(df_sst_rows)} 行")

    # 3. 提取非 SST 文件的所有行
    # (根據您的要求，直接使用 Without SST 的所有行)
    df_base = df_no_sst_source.copy()

    # 4. 合併
    # 將 SST 行追加到 Base 行後面
    df_final = pd.concat([df_base, df_sst_rows], ignore_index=True)

    # 5. 驗證與保存
    final_count = len(df_final)
    print(f" -> 合併後總行數: {final_count} 行")

    if final_count == 568:
        print("✅ 行數驗證通過 (568行)！")
    else:
        print(f"⚠️ 注意：最終行數為 {final_count}，與預期的 568 不同，請檢查原始數據。")

    # 保存
    df_final.to_csv(output_path, index=False)
    print(f"\n✅ 新文件已保存至: {output_path}")

if __name__ == "__main__":
    merge_attribution_files()