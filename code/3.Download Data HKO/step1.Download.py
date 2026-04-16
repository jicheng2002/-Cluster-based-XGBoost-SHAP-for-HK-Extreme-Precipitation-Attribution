import os
import requests
import time
import urllib3
import pandas as pd
import io

# 禁用安全警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- 1. 配置下載根目錄 ---
base_output_dir = r"D:\A-Projects\Extreme Precipitation HK Project\HKO_Official_Met_Data"

# --- 2. 定義氣象要素 (新增 SST) ---
elements = {
    'WSPD': 'Wind',        # 風速
    'TEMP': 'Temperature', # 氣溫
    'RH':   'Humidity',    # 相對濕度
    'MSLP': 'Pressure',    # 氣壓 (Mean Sea Level Pressure)
    'STEMP': 'SST'         # [新增] 海表面溫度 (Sea Temperature)
}

# --- 3. 定義站點 (已更新您的列表) ---
stations = {
    # --- 標準 AWS 站點 (極大機率下載成功) ---
    "CCH": "Cheung Chau",
    "EPC": "Ping Chau",
    "GI": "Green Island",
    "HKA": "Hong Kong International Airport",
    "HKO": "Hong Kong Observatory",
    "HPV": "Happy Valley",
    "JKB": "Tseung Kwan O",
    "KAT": "Kat O",
    "KFB": "Kadoorie Farm",
    "KP": "King's Park",
    "KSC": "Kau Sai Chau",
    "LAM": "Lamma Island",
    "LFS": "Lau Fau Shan",
    "PEN": "Peng Chau",
    "PLC": "Tai Mei Tuk",
    "SE": "Kai Tak",
    "SEK": "Shek Kong",
    "SHA": "Sha Tin",
    "SKW": "Shau Kei Wan",
    "SLW": "Sha Lo Wan",
    "SSH": "Sheung Shui",
    "SSP": "Sham Shui Po",
    "TAP": "Tap Mun",
    "TC": "Tate's Cairn",
    "TKL": "Ta Kwu Ling",
    "TMS": "Tai Mo Shan",
    "TWN": "Tsuen Wan Ho Koon",
    "TYW": "Tsak Yue Wu",
    "VP1": "The Peak",
    "WGL": "Waglan Island", # SST 主要來源
    "WLP": "Wetland Park",
    "NP": "North Point",     # SST 可能來源 (補充)

    # --- 可能存在代碼變更或 API 不支持的站點 ---
    "BRI": "Beas River (Old Code?)",      
    "BR1": "Beas River",                  # 修正：通常 API 用 BR1
    "CPH": "Central Plaza/Pier?",       
    "CP1": "Central Pier",                # 修正：通常 API 用 CP1
    "PPC": "Pump House?",               
    "QUI": "Queen's Pier?",             
    "TMR": "Tuen Mun Reservoir?",       
    "TTC": "Tai Tam / Tate's?",         
    "TUI": "Tuen Mun (Old Code?)",      
    "TU1": "Tuen Mun Children Home",      # 修正：通常 API 用 TU1

    # --- 特定雨量站 Rxx 系列 ---
    "R11": "Rain Gauge R11",
    "R12": "Rain Gauge R12",
    "R14": "Rain Gauge R14",
    "R18": "Rain Gauge R18",
    "R21": "Rain Gauge R21",
    "R22": "Rain Gauge R22",
    "R23": "Rain Gauge R23",
    "R24": "Rain Gauge R24",
    "R28": "Rain Gauge R28",
    "R29": "Rain Gauge R29",
    "R31": "Rain Gauge R31"
}

def clean_and_save_csv(content_bytes, save_path):
    """
    核心清洗函數：
    1. 從字節流讀取 CSV
    2. 跳過前兩行 (中文標題)
    3. 重命名列 (去除中文)
    4. 保存為標準 CSV
    """
    try:
        # HKO CSV 通常前兩行是標題，第三行(index=2)才是 Header
        # 使用 utf-8 解碼讀取
        df = pd.read_csv(io.BytesIO(content_bytes), header=2, skipinitialspace=True, encoding='utf-8')
        
        # 定義列名映射 (強制轉為純英文)
        new_columns = {}
        for col in df.columns:
            col_str = str(col)
            if "Year" in col_str: new_columns[col] = "Year"
            elif "Month" in col_str: new_columns[col] = "Month"
            elif "Day" in col_str: new_columns[col] = "Day"
            elif "Value" in col_str: new_columns[col] = "Value"
            elif "Completeness" in col_str: new_columns[col] = "Completeness"
            else:
                # 如果沒有關鍵字，則保留列名中的英文字符 (ASCII)
                clean_name = "".join([c for c in col_str if c.isascii()]).strip()
                new_columns[col] = clean_name
        
        # 執行重命名
        df.rename(columns=new_columns, inplace=True)
        
        # 只保留有用的列
        valid_cols = [c for c in df.columns if c in ["Year", "Month", "Day", "Value"]]
        if valid_cols:
            df = df[valid_cols]
        
        # 保存為純净 CSV
        df.to_csv(save_path, index=False, encoding='utf-8')
        return True
    except Exception as e:
        # 有些文件可能只有一行標題，嘗試 header=0
        try:
            df = pd.read_csv(io.BytesIO(content_bytes), header=0, skipinitialspace=True, encoding='utf-8')
            # (重複上面的清洗邏輯，略簡化)
            valid_cols = [c for c in df.columns if "Year" in c or "Value" in c]
            if valid_cols:
                df.to_csv(save_path, index=False, encoding='utf-8')
                return True
        except:
            print(f"    [Error Cleaning] {e}")
            return False

def download_integrated_clean():
    # HKO 統一 API 格式
    base_url_pattern = "https://data.weather.gov.hk/weatherAPI/cis/csvfile/{}/ALL/daily_{}_{}_ALL.csv"
    
    print(f"=== HKO 氣象數據下載 (含 SST) ===")
    print(f"目標路徑: {base_output_dir}\n")
    
    total_success = 0
    
    for elem_code, elem_folder in elements.items():
        print(f"\n{'='*10} 處理要素: {elem_folder} ({elem_code}) {'='*10}")
        current_output_dir = os.path.join(base_output_dir, elem_folder)
        os.makedirs(current_output_dir, exist_ok=True)
        
        for code, name in stations.items():
            # 構建 URL
            url = base_url_pattern.format(code, code, elem_code)
            
            # 對於 SST，只有 WGL 和 NP 比較可能成功，其他站點跳過以節省時間
            if elem_code == 'STEMP' and code not in ['WGL', 'NP', 'CCH']: 
                continue

            safe_name = name.replace(" ", "").replace("'", "").replace("(", "").replace(")", "")
            filename = f"{code}_{safe_name}_{elem_folder}_Daily_Clean.csv"
            save_path = os.path.join(current_output_dir, filename)
            
            # 檢查是否已下載
            if os.path.exists(save_path) and os.path.getsize(save_path) > 1024:
                continue

            # HKO 服務器對請求頻率敏感，設置超時
            timeout_val = 60 
            verify_ssl = False # 避免 SSL 證書報錯
            
            print(f"  正在下載: {code:<5} ...", end="\r")

            try:
                headers = {'User-Agent': 'Mozilla/5.0'}
                r = requests.get(url, headers=headers, timeout=timeout_val, verify=verify_ssl)
                
                if r.status_code == 200:
                    # 檢查內容是否有效
                    if b"Date" in r.content[:200] or b"Year" in r.content[:200]:
                        success = clean_and_save_csv(r.content, save_path)
                        if success:
                            print(f"  [v] 下載並清洗成功: {code} - {name}" + " "*10)
                            total_success += 1
                    else:
                        pass # 內容無效 (例如 HTML 錯誤頁面)
                else:
                    pass # 404 Not Found
                    
            except Exception as e:
                print(f"  [!] 失敗: {code} - {e}" + " "*10)
            
            # 禮貌性延遲
            time.sleep(0.2)

    print(f"\n\n=== 全部完成 ===")
    print(f"成功處理文件數: {total_success}")

if __name__ == "__main__":
    download_integrated_clean()