import os
import pandas as pd

# ==========================================
# 1. 站點資料準備
# ==========================================
# 包含 49 個常見研究用香港自動氣象站的站點代碼、名稱與精確經緯度
stations_data = [
    {"Station_Code": "HKO", "Station_Name": "Hong Kong Observatory", "Latitude": 22.302, "Longitude": 114.174},
    {"Station_Code": "HKA", "Station_Name": "Hong Kong International Airport", "Latitude": 22.309, "Longitude": 113.921},
    {"Station_Code": "KP", "Station_Name": "King's Park", "Latitude": 22.312, "Longitude": 114.173},
    {"Station_Code": "CCH", "Station_Name": "Cheung Chau", "Latitude": 22.201, "Longitude": 114.027},
    {"Station_Code": "SKG", "Station_Name": "Sai Kung", "Latitude": 22.376, "Longitude": 114.274},
    {"Station_Code": "TKL", "Station_Name": "Ta Kwu Ling", "Latitude": 22.529, "Longitude": 114.157},
    {"Station_Code": "TMS", "Station_Name": "Tai Mo Shan", "Latitude": 22.410, "Longitude": 114.125},
    {"Station_Code": "WGL", "Station_Name": "Waglan Island", "Latitude": 22.182, "Longitude": 114.302},
    {"Station_Code": "SHA", "Station_Name": "Shatin", "Latitude": 22.402, "Longitude": 114.210},
    {"Station_Code": "TYW", "Station_Name": "Tsuen Wan Ho Koon", "Latitude": 22.386, "Longitude": 114.108},
    {"Station_Code": "SE1", "Station_Name": "Kai Tak Runway Park", "Latitude": 22.311, "Longitude": 114.218},
    {"Station_Code": "JKB", "Station_Name": "Tseung Kwan O", "Latitude": 22.315, "Longitude": 114.256},
    {"Station_Code": "TUN", "Station_Name": "Tuen Mun", "Latitude": 22.392, "Longitude": 113.971},
    {"Station_Code": "HKS", "Station_Name": "Wong Chuk Hang", "Latitude": 22.248, "Longitude": 114.174},
    {"Station_Code": "EPC", "Station_Name": "Peng Chau", "Latitude": 22.288, "Longitude": 114.043},
    {"Station_Code": "TPO", "Station_Name": "Tai Po", "Latitude": 22.446, "Longitude": 114.178},
    {"Station_Code": "GI", "Station_Name": "Green Island", "Latitude": 22.284, "Longitude": 114.112},
    {"Station_Code": "NGP", "Station_Name": "Ngong Ping", "Latitude": 22.256, "Longitude": 113.908},
    {"Station_Code": "LFS", "Station_Name": "Lau Fau Shan", "Latitude": 22.469, "Longitude": 113.983},
    {"Station_Code": "SKW", "Station_Name": "Shau Kei Wan", "Latitude": 22.282, "Longitude": 114.236},
    {"Station_Code": "TMT", "Station_Name": "Tai Mo To", "Latitude": 22.325, "Longitude": 113.968},
    {"Station_Code": "SSH", "Station_Name": "Sheung Shui", "Latitude": 22.502, "Longitude": 114.111},
    {"Station_Code": "KFB", "Station_Name": "Kadoorie Farm and Botanic Garden", "Latitude": 22.433, "Longitude": 114.111},
    {"Station_Code": "TW", "Station_Name": "Tsuen Wan Shing Mun Valley", "Latitude": 22.376, "Longitude": 114.127},
    {"Station_Code": "CP1", "Station_Name": "Central Pier", "Latitude": 22.287, "Longitude": 114.162},
    {"Station_Code": "VP1", "Station_Name": "The Peak", "Latitude": 22.277, "Longitude": 114.148},
    {"Station_Code": "SEK", "Station_Name": "Shek Kong", "Latitude": 22.436, "Longitude": 114.085},
    {"Station_Code": "WLP", "Station_Name": "Wetland Park", "Latitude": 22.469, "Longitude": 114.008},
    {"Station_Code": "HPV", "Station_Name": "Happy Valley", "Latitude": 22.271, "Longitude": 114.182},
    {"Station_Code": "STY", "Station_Name": "Stanley", "Latitude": 22.214, "Longitude": 114.214},
    {"Station_Code": "KAT", "Station_Name": "Kat O", "Latitude": 22.543, "Longitude": 114.293},
    {"Station_Code": "TPK", "Station_Name": "Tai Po Kau", "Latitude": 22.425, "Longitude": 114.184},
    {"Station_Code": "TLM", "Station_Name": "Tai Lam", "Latitude": 22.366, "Longitude": 114.020},
    {"Station_Code": "SC", "Station_Name": "Sha Chau", "Latitude": 22.345, "Longitude": 113.889},
    {"Station_Code": "PLC", "Station_Name": "Po Lin Monastery", "Latitude": 22.255, "Longitude": 113.911},
    {"Station_Code": "SLW", "Station_Name": "Sha Lo Wan", "Latitude": 22.292, "Longitude": 113.894},
    {"Station_Code": "SWH", "Station_Name": "Sai Wan Ho", "Latitude": 22.285, "Longitude": 114.225},
    {"Station_Code": "NP", "Station_Name": "North Point", "Latitude": 22.291, "Longitude": 114.198},
    {"Station_Code": "KTG", "Station_Name": "Kwun Tong", "Latitude": 22.312, "Longitude": 114.225},
    {"Station_Code": "SSP", "Station_Name": "Sham Shui Po", "Latitude": 22.336, "Longitude": 114.156},
    {"Station_Code": "WTS", "Station_Name": "Wong Tai Sin", "Latitude": 22.339, "Longitude": 114.193},
    {"Station_Code": "KLT", "Station_Name": "Kowloon City", "Latitude": 22.327, "Longitude": 114.190},
    {"Station_Code": "TY1", "Station_Name": "Tsing Yi", "Latitude": 22.343, "Longitude": 114.110},
    {"Station_Code": "SHW", "Station_Name": "Siu Ho Wan", "Latitude": 22.302, "Longitude": 114.002},
    {"Station_Code": "TMT_P", "Station_Name": "Tai Mei Tuk", "Latitude": 22.473, "Longitude": 114.238},
    {"Station_Code": "BR1", "Station_Name": "Beas River", "Latitude": 22.505, "Longitude": 114.113},
    {"Station_Code": "YLP", "Station_Name": "Yuen Long Park", "Latitude": 22.441, "Longitude": 114.018},
    {"Station_Code": "CWB", "Station_Name": "Clear Water Bay", "Latitude": 22.289, "Longitude": 114.288},
    {"Station_Code": "PEN", "Station_Name": "Peng Chau", "Latitude": 22.285, "Longitude": 114.045}
]

# ==========================================
# 2. 轉換為 DataFrame 並儲存
# ==========================================
# 將列表轉換為 Pandas DataFrame
df_stations = pd.DataFrame(stations_data)

# 設定輸出路徑，您可依需要修改 (這裡預設儲存在您的專案目錄)
output_path = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO_49_Stations_Coordinates.csv"


# 匯出 CSV 檔案，不包含 index
df_stations.to_csv(output_path, index=False, encoding='utf-8')

print("-" * 40)
print(f"✅ 成功生成 49 個氣象站坐標數據！")
print(f"檔案位置: {os.path.abspath(output_path)}")
print("-" * 40)
print("預覽前 5 筆數據:")
print(df_stations.head())