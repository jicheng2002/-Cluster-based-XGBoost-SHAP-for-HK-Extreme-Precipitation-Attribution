import os
import pandas as pd
import re

# --- 路徑設定 ---
BASE_DIR = r"D:\A-Projects\Extreme Precipitation HK Project"
# 檢查 Index 文件 (乾淨數據)
INDEX_DIR = os.path.join(BASE_DIR, "Precipitation", "Pre_Index", "Pmx") 
# 檢查白名單來源 (確保路徑正確)
FILTER_DIR = os.path.join(BASE_DIR, "Precipitation", "HKO_Station_Effective")

# --- 設定 ---
PERIODS = {
    "Period1": (1985, 2005),
    "Period2": (2005, 2025)
}
REQUIRED_YEARS = 3

def get_code(filename):
    """
    更強大的檔名匹配函數
    能識別: rf_N05_hourly.csv, rfhourlyN05.csv, N05.csv
    """
    # 1. 最常見格式: rf_CODE_hourly.csv
    match1 = re.search(r'rf_([A-Z0-9]+)_hourly\.csv', filename, re.IGNORECASE)
    if match1: return match1.group(1).upper()
    
    # 2. 變體格式: rfhourlyCODE.csv
    match2 = re.search(r'rfhourly([A-Z0-9]+)\.csv', filename, re.IGNORECASE)
    if match2: return match2.group(1).upper()
    
    # 3. 簡單格式: CODE.csv (且 CODE 是2-4位的大寫字母數字)
    match3 = re.search(r'^([A-Z0-9]{2,4})\.csv$', filename, re.IGNORECASE)
    if match3: return match3.group(1).upper()
    
    return None

def check_stations_availability():
    print(f"Checking whitelist source: {FILTER_DIR}")
    print(f"Checking data source: {INDEX_DIR}\n")
    
    # 1. 獲取白名單
    whitelist = set()
    if os.path.exists(FILTER_DIR):
        files = os.listdir(FILTER_DIR)
        print(f"-> Found {len(files)} files in whitelist folder. Parsing names...")
        
        for f in files:
            c = get_code(f)
            if c: 
                whitelist.add(c)
            else:
                # 如果匹配失敗，打印幾個例子看看 (除錯用)
                if len(whitelist) < 3: 
                    print(f"   [Debug] Skipped file (no code found): {f}")
    else:
        print(f"[Error] Whitelist folder not found: {FILTER_DIR}")
        return
    
    print(f"-> Successfully identified {len(whitelist)} target stations.\n")
    
    if len(whitelist) == 0:
        print("[Error] No valid stations found. Please check 'FILTER_DIR' path and filenames.")
        return

    print(f"{'Station':<10} | {'P1 Years':<10} | {'P2 Years':<10} | {'Status'}")
    print("-" * 65)
    
    p1_valid = []
    p2_valid = []
    
    # 2. 檢查數據
    for code in sorted(list(whitelist)):
        # 構建可能的路徑
        candidates = [f"rf_{code}_hourly.csv", f"{code}.csv", f"rfhourly{code}.csv"]
        df = pd.DataFrame()
        found = False
        
        for fname in candidates:
            fpath = os.path.join(INDEX_DIR, fname)
            if os.path.exists(fpath):
                try:
                    df = pd.read_csv(fpath)
                    found = True
                    break
                except: pass
        
        if found and 'Year' in df.columns:
            years = df['Year'].unique()
            p1_count = len([y for y in years if PERIODS['Period1'][0] <= y <= PERIODS['Period1'][1]])
            p2_count = len([y for y in years if PERIODS['Period2'][0] <= y <= PERIODS['Period2'][1]])
            
            status = []
            if p1_count < REQUIRED_YEARS: status.append(f"Drop P1 ({p1_count}y)")
            else: p1_valid.append(code)
            
            if p2_count < REQUIRED_YEARS: status.append(f"Drop P2 ({p2_count}y)")
            else: p2_valid.append(code)
            
            status_str = ", ".join(status) if status else "OK"
            print(f"{code:<10} | {p1_count:<10} | {p2_count:<10} | {status_str}")
            
        else:
            print(f"{code:<10} | {'-':<10} | {'-':<10} | Missing Index File")

    print("-" * 65)
    print(f"Period 1 ({PERIODS['Period1'][0]}-{PERIODS['Period1'][1]}) Valid: {len(p1_valid)}")
    print(f"Period 2 ({PERIODS['Period2'][0]}-{PERIODS['Period2'][1]}) Valid: {len(p2_valid)}")
    
    missing_in_p1 = set(p2_valid) - set(p1_valid)
    if missing_in_p1:
        print(f"\n[Answer] Stations in P2 but DROPPED in P1: {sorted(list(missing_in_p1))}")
        print("Reason: These stations likely started operating after 2000.")
    else:
        print("\n[Answer] Both periods have the same stations.")

if __name__ == "__main__":
    check_stations_availability()