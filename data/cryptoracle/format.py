import os
import json
import pandas as pd
import glob

CUR_DIR = os.path.dirname(os.path.abspath(__file__))

def process_files():
    """
    读取目录中的所有JSON文件（sample.json除外），
    处理数据，并将其保存为每个token一个的Parquet文件。
    """
    json_files = glob.glob(os.path.join(CUR_DIR, '*.json'))
    json_files = [f for f in json_files if 'sample.json' not in os.path.basename(f)]

    if not json_files:
        print("没有找到需要处理的JSON文件。")
        return

    print(f"找到以下JSON文件进行处理: {[os.path.basename(f) for f in json_files]}")

    token_data = {}

    for file_path in json_files:
        print(f"正在处理 {os.path.basename(file_path)}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if not isinstance(data, list):
                    print(f"警告: {os.path.basename(file_path)} 文件内容期望是列表，实际为 {type(data)}。已跳过。")
                    continue
                
                for token_info in data:
                    token = token_info.get('token')
                    if not token:
                        continue

                    if token not in token_data:
                        token_data[token] = []
                    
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
                            token_data[token].append(record)
        except json.JSONDecodeError:
            print(f"解析 {os.path.basename(file_path)} 的JSON时出错。已跳过。")
        except Exception as e:
            print(f"处理 {os.path.basename(file_path)} 时发生错误: {e}")


    if not token_data:
        print("在JSON文件中未找到token数据。")
        return

    for token, records in token_data.items():
        if not records:
            print(f"token {token} 没有记录。已跳过。")
            continue
        
        print(f"正在为token创建DataFrame: {token}")
        df = pd.DataFrame(records)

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
        df = df.sort_values(by='startTime', ascending=True).reset_index(drop=True)

        output_path = os.path.join(CUR_DIR, f'{token}.parquet')
        try:
            df.to_parquet(output_path, index=False)
            print(f"成功将 {token} 数据保存至 {output_path}")
        except Exception as e:
            print(f"保存 {token} 的parquet文件失败: {e}")

if __name__ == "__main__":
    process_files()
