import os
import csv

def convert_rainfall_txt_to_csv(txt_folder_path, csv_folder_path):
    """
    批量将包含降雨量数据的txt文件转换为csv文件。

    Args:
        txt_folder_path (str): 存放源txt文件的文件夹路径。
        csv_folder_path (str): 存放输出csv文件的文件夹路径。
    """
    # 1. 确保输出文件夹存在，如果不存在则创建
    os.makedirs(csv_folder_path, exist_ok=True)
    print(f"输出文件夹 '{csv_folder_path}' 已准备就绪。")

    # 2. 遍历源文件夹中的所有文件
    try:
        filenames = os.listdir(txt_folder_path)
    except FileNotFoundError:
        print(f"错误：找不到源文件夹 '{txt_folder_path}'。请检查路径是否正确。")
        return

    for filename in filenames:
        # 确保只处理 .txt 文件
        if filename.endswith('.txt'):
            input_filepath = os.path.join(txt_folder_path, filename)
            
            # 创建对应的输出csv文件名
            output_filename = filename.replace('.txt', '.csv')
            output_filepath = os.path.join(csv_folder_path, output_filename)
            
            print(f"正在处理文件: {filename} -> {output_filename}")

            try:
                # 3. 读取txt文件并写入csv文件
                with open(input_filepath, 'r', encoding='utf-8') as infile, \
                     open(output_filepath, 'w', newline='', encoding='utf-8') as outfile:
                    
                    csv_writer = csv.writer(outfile)
                    
                    # 定义新的、更规范的CSV表头
                    csv_header = ['Date', 'Hour', 'Rainfall_mm', 'IsIncomplete']
                    csv_writer.writerow(csv_header)
                    
                    # 跳过txt文件的前两行 (注释和原始表头)
                    next(infile) 
                    next(infile)
                    
                    # 4. 处理数据行
                    for line in infile:
                        line = line.strip()
                        if not line:  # 跳过空行
                            continue
                        
                        parts = line.split()
                        date_str = parts[0]
                        hour_str = parts[1]
                        rainfall_str = parts[2]
                        
                        is_incomplete = 0  # 默认数据是完整的
                        
                        # 检查并处理 '*' 标记
                        if rainfall_str.endswith('*'):
                            rainfall_value = rainfall_str.replace('*', '')
                            is_incomplete = 1 # 标记为数据不完整
                        else:
                            rainfall_value = rainfall_str
                        
                        # 写入新行到csv文件
                        csv_writer.writerow([date_str, hour_str, rainfall_value, is_incomplete])
            
            except Exception as e:
                print(f"处理文件 {filename} 时发生错误: {e}")

    print("\n所有文件处理完成！")


# --- 如何使用 ---
if __name__ == "__main__":
    # 1. 请在这里修改为您的txt文件所在的文件夹路径
    # 例如: r"C:\Users\YourUser\Desktop\Rainfall_TXT"
    # 注意：路径中的反斜杠 \ 可能需要双写 \\，或者在字符串前加 r
    source_txt_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data"

    # 2. 请在这里修改为您希望保存csv文件的文件夹路径
    # 例如: r"C:\Users\YourUser\Desktop\Rainfall_CSV_Output"
    destination_csv_folder = r"D:\A-Projects\Extreme Precipitation HK Project\Precipitation\HKO-data-CSV"

    # 检查路径是否已更新
    if "请在这里输入" in source_txt_folder or "请在这里输入" in destination_csv_folder:
        print("="*60)
        print("请先在代码中设置 'source_txt_folder' 和 'destination_csv_folder' 的路径！")
        print("="*60)
    else:
        # 执行转换函数
        convert_rainfall_txt_to_csv(source_txt_folder, destination_csv_folder)