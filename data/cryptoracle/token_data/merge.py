import os
import json
import pandas as pd
import glob
from collections import defaultdict

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
MONTHLY_DIR = os.path.join(CUR_DIR, "..", "monthly_data")

def merge_monthly_data():
    """
    读取 monthly_data 目录中的所有JSON文件，将每个token的所有月份数据合并，
    并将其保存为每个token一个的Parquet文件。
    """
    json_files = glob.glob(os.path.join(MONTHLY_DIR, '*.json'))

    if not json_files:
        print("没有找到需要处理的JSON文件。")
        return

    print(f"找到 {len(json_files)} 个JSON文件进行处理。")

    token_files = defaultdict(list)
    for f_path in json_files:
        filename = os.path.basename(f_path)
        parts = filename.split('_')
        if len(parts) >= 2:
            token = parts[0]
            token_files[token].append(f_path)
        else:
            print(f"文件名格式不正确，已跳过: {filename}")

    for token, files in token_files.items():
        print(f"正在处理 token: {token}")
        all_records = []

        # 为了避免月份重复导致文件被多次读取，先对文件列表去重
        for file_path in sorted(list(set(files))):
            print(f"  正在读取 {os.path.basename(file_path)}...")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if not content.strip():
                        print(f"  文件 {os.path.basename(file_path)} 为空，已跳过。")
                        continue
                    f.seek(0)
                    data = json.load(f)

                token_info_list = []
                if isinstance(data, dict):
                    token_info_list = [data]
                elif isinstance(data, list):
                    token_info_list = data
                else:
                    print(f"警告: {os.path.basename(file_path)} 文件内容期望是字典或列表，实际为 {type(data)}。已跳过。")
                    continue
                
                for token_info in token_info_list:
                    if token_info.get('token') and token_info.get('token') != token:
                        print(f"  警告: 文件 {os.path.basename(file_path)} 中的 token ({token_info.get('token')}) 与文件名中的 token ({token}) 不匹配。")

                    time_periods = token_info.get('timePeriods', [])
                    for time_period in time_periods:
                        record = {'startTime': time_period.get('startTime')}
                        
                        measurements = time_period.get('data', [])
                        for measurement in measurements:
                            endpoint = measurement.get('endpoint')
                            value = measurement.get('value')
                            if endpoint:
                                record[endpoint] = value
                        
                        if record.get('startTime'):
                            all_records.append(record)

            except json.JSONDecodeError:
                print(f"  解析 {os.path.basename(file_path)} 的JSON时出错。已跳过。")
            except Exception as e:
                print(f"  处理 {os.path.basename(file_path)} 时发生错误: {e}")

        if not all_records:
            print(f"token {token} 没有记录。已跳过。")
            continue
        
        print(f"正在为token创建DataFrame: {token}，共 {len(all_records)} 条记录")
        df = pd.DataFrame(all_records)

        if 'startTime' in df.columns:
            cols = df.columns.tolist()
            cols.remove('startTime')
            cols.sort()
            df = df[['startTime'] + cols]

        for col in df.columns:
            if col != 'startTime':
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df['startTime'] = pd.to_datetime(df['startTime'])
        # json文件中的startTime是utc+8时间，转换为utc时间
        df['startTime'] = df['startTime'] - pd.Timedelta(hours=8)
        df = df.sort_values(by='startTime', ascending=True)
        
        # 去除可能存在的重复数据
        df = df.drop_duplicates(subset=['startTime']).reset_index(drop=True)

        output_path = os.path.join(CUR_DIR, f'{token}.parquet')
        try:
            df.to_parquet(output_path, index=False)
            print(f"成功将 {token} 数据保存至 {output_path}")
        except Exception as e:
            print(f"保存 {token} 的parquet文件失败: {e}")

if __name__ == "__main__":
    merge_monthly_data()