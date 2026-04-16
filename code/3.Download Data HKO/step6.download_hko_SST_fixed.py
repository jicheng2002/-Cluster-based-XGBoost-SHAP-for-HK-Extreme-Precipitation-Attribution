import os
import requests
import time
import urllib3
import pandas as pd
import io

# 禁用安全警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- 1. 配置下載根目錄 ---
# 請確保這是您存放數據的文件夾
base_output_dir = r"D:\A-Projects\Extreme Precipitation HK Project\HKO_Official_Met_Data"

# --- 2. 修正後的要素代碼 ---
# 關鍵修改：鍵名(API Code) 必須是 'SST'，而不是 'STEMP'
elements = {
    'SST': 'SST',          # 海表面溫度 (修正為 SST)
    'MSLP': 'Pressure',    # 氣壓 (確保氣壓也能下載)
}

# --- 3. 站點列表 ---
# 海溫主要來自橫瀾島 (WGL) 和北角 (NP)
stations = {
    "WGL": "Waglan Island",
    "NP": "North Point",
    "CCH": "Cheung Chau",  # 氣壓常用站點
    "HKO": "Hong Kong Observatory",
    "HKA": "Hong Kong International Airport",
    "KP": "King's Park"
}

def clean_and_save_csv(content_bytes, save_path):
    """ 清洗並保存 CSV """
    try:
        # HKO CSV 通常前兩行是標題，第三行(index=2)才是 Header
        df = pd.read_csv(io.BytesIO(content_bytes), header=2, skipinitialspace=True, encoding='utf-8')
        
        # 強制重命名列
        new_columns = {}
        for col in df.columns:
            col_str = str(col)
            if "Year" in col_str: new_columns[col] = "Year"
            elif "Month" in col_str: new_columns[col] = "Month"
            elif "Day" in col_str: new_columns[col] = "Day"
            elif "Value" in col_str: new_columns[col] = "Value"
            else:
                # 保留英文字符
                clean_name = "".join([c for c in col_str if c.isascii()]).strip()
                new_columns[col] = clean_name
        
        df.rename(columns=new_columns, inplace=True)
        
        # 只保留有效列
        valid_cols = [c for c in df.columns if c in ["Year", "Month", "Day", "Value"]]
        if valid_cols:
            df = df[valid_cols]
            df.to_csv(save_path, index=False, encoding='utf-8')
            return True
        return False
    except Exception as e:
        # 備用方案：嘗試 header=0
        try:
            df = pd.read_csv(io.BytesIO(content_bytes), header=0, skipinitialspace=True, encoding='utf-8')
            valid_cols = [c for c in df.columns if "Year" in c or "Value" in c]
            if valid_cols:
                df.to_csv(save_path, index=False, encoding='utf-8')
                return True
        except:
            return False

def download_specific_elements():
    # 正確的 URL 模式: .../daily_<Station>_<Element>_ALL.csv
    base_url_pattern = "https://data.weather.gov.hk/weatherAPI/cis/csvfile/{}/ALL/daily_{}_{}_ALL.csv"
    
    print(f"=== HKO 海溫(SST) 與 氣壓(MSLP) 修復下載 ===")
    
    total_success = 0
    
    for elem_code, elem_folder in elements.items():
        print(f"\n>>> 正在處理: {elem_folder} (API代碼: {elem_code})")
        current_output_dir = os.path.join(base_output_dir, elem_folder)
        os.makedirs(current_output_dir, exist_ok=True)
        
        for code, name in stations.items():
            # 策略過濾：SST 只嘗試 WGL, NP
            if elem_code == 'SST' and code not in ['WGL', 'NP']:
                continue
                
            url = base_url_pattern.format(code, code, elem_code)
            filename = f"{code}_{name.replace(' ', '')}_{elem_folder}_Daily_Clean.csv"
            save_path = os.path.join(current_output_dir, filename)
            
            # 簡單進度顯示
            print(f"   請求: {code} ... ", end="")
            
            try:
                # 設置較長超時，避免中斷
                r = requests.get(url, timeout=30, verify=False)
                
                if r.status_code == 200:
                    if b"Year" in r.content[:300] or b"Date" in r.content[:300]:
                        if clean_and_save_csv(r.content, save_path):
                            print(f"[成功] -> {filename}")
                            total_success += 1
                        else:
                            print(f"[失敗] 格式解析錯誤")
                    else:
                        print(f"[無數據] 內容無效")
                else:
                    print(f"[404] 文件不存在")
                    
            except Exception as e:
                print(f"[錯誤] {e}")
            
            time.sleep(0.5) # 避免頻率過快

    print(f"\n=== 下載結束，成功獲取 {total_success} 個文件 ===")

if __name__ == "__main__":
    download_specific_elements()