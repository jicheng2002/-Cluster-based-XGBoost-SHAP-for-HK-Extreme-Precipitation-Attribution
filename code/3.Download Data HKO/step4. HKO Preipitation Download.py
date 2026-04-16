import os
import requests
import time
import urllib3
import pandas as pd
import io

# 禁用安全警告
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# --- 1. 配置路徑 ---
base_precip_dir = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation"
update_output_dir = os.path.join(base_precip_dir, "Daily_Update_2023_2025")
os.makedirs(update_output_dir, exist_ok=True)

# --- 2. 定義站點 (精確對應圖片中的 49 個文件) ---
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
    "WGL": "Waglan Island",
    "WLP": "Wetland Park",

    # --- 可能存在代碼變更或 API 不支持的站點 (可能下載失敗) ---
    # 註：API 通常用 BR1 代替 BRI, TU1 代替 TUI, CP1 代替 CPH 等
    "BRI": "Beas River (Old Code?)",      # API可能需要 BR1
    "CPH": "Central Plaza/Pier?",         # API可能需要 CP1
    "PPC": "Pump House?",                 # 未知代碼
    "QUI": "Queen's Pier?",               # 舊站點
    "TMR": "Tuen Mun Reservoir?",         # 未知代碼
    "TTC": "Tai Tam / Tate's?",           # 未知代碼
    "TUI": "Tuen Mun (Old Code?)",        # API可能需要 TU1

    # --- 特定雨量站 Rxx 系列 (API 可能不公開日數據) ---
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

# --- 3. 核心處理函數 ---

def download_and_extract_2023_2025(station_code, station_name):
    # URL 構造: 嘗試使用列表中的代碼
    url = f"https://data.weather.gov.hk/weatherAPI/cis/csvfile/{station_code}/ALL/daily_{station_code}_RF_ALL.csv"
    
    # 構建乾淨的文件名
    safe_name = station_name.replace(" ", "").replace("?", "").replace("/", "_")
    filename = f"{station_code}_{safe_name}_RF_Daily_2023_2025.csv"
    save_path = os.path.join(update_output_dir, filename)
    
    timeout_val = 60 if station_code == 'HKO' else 30
    verify_ssl = False if station_code == 'HKO' else True
    
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        r = requests.get(url, headers=headers, timeout=timeout_val, verify=verify_ssl)
        
        if r.status_code == 200:
            try:
                # 跳過前兩行元數據，讀取 CSV
                df = pd.read_csv(io.BytesIO(r.content), header=2, skipinitialspace=True, encoding='utf-8')
            except:
                return False

            # 清洗列名
            new_columns = {}
            for col in df.columns:
                col_str = str(col)
                if "Year" in col_str: new_columns[col] = "Year"
                elif "Month" in col_str: new_columns[col] = "Month"
                elif "Day" in col_str: new_columns[col] = "Day"
                elif "Value" in col_str: new_columns[col] = "Value"
            
            df.rename(columns=new_columns, inplace=True)
            
            required_cols = ["Year", "Month", "Day", "Value"]
            if not all(c in df.columns for c in required_cols):
                return False
                
            # 轉換類型並篩選年份
            df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
            df['Value'] = pd.to_numeric(df['Value'], errors='coerce')
            df.dropna(subset=['Year'], inplace=True)
            df['Year'] = df['Year'].astype(int)
            
            df_filtered = df[df['Year'].isin([2023, 2024, 2025])]
            
            if df_filtered.empty:
                return False
            
            df_filtered = df_filtered[required_cols]
            df_filtered.to_csv(save_path, index=False, encoding='utf-8')
            return True
        else:
            return False

    except Exception as e:
        print(f"  [Error] {station_code}: {e}")
        return False

# --- 4. 主程序 ---

if __name__ == "__main__":
    print(f"=== HKO 降水數據更新 (目標: 49 個站點) ===")
    print(f"保存路徑: {update_output_dir}\n")
    
    count_success = 0
    total = len(stations)
    
    for i, (code, name) in enumerate(stations.items()):
        print(f"[{i+1}/{total}] 正在嘗試: {code:<4} ...", end="\r")
        
        success = download_and_extract_2023_2025(code, name)
        
        if success:
            print(f"[{i+1}/{total}] [v] 下載成功: {code} - {name}" + " "*20)
            count_success += 1
        else:
            # 這裡不報錯，只是靜默跳過，方便您最後統計
            pass
            
        time.sleep(0.2)
        
    print(f"\n\n=== 完成 ===")
    print(f"嘗試站點數: {total}")
    print(f"成功下載數: {count_success}")
    print(f"預計失敗數: {total - count_success} (包含 BRI, TUI, Rxx 等非標準 API 代碼)")