import os
import glob
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime

#
# ----------------- 配置 -----------------
#
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    PROJECT_ROOT = os.getcwd()

# --- 路径配置 ---
# Parquet文件所在的目录
DATASET_DIR = os.path.join(PROJECT_ROOT, 'crypto', 'news')
# 原始新闻JSON文件所在的根目录
NEWS_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'coindest', 'news')

# --- 要添加的特征 ---
FEATURE_TO_ADD = 'sentiment'

def build_sentiment_map(folder_path: str) -> dict:
    """
    为单个新闻文件夹构建一个从时间戳到情绪值的映射。
    这个映射的键是 'YYYY-MM-DD HH:MM:SS' 格式的时间字符串，
    值是新闻的 'SENTIMENT' 字段。
    """
    sentiment_map = {}
    json_files = glob.glob(os.path.join(folder_path, '*.json'))

    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, dict):
                news_list = data.get('Data', [])
            elif isinstance(data, list):
                news_list = data
            else:
                continue

            for news_item in news_list:
                published_on = news_item.get('PUBLISHED_ON')
                sentiment = news_item.get('SENTIMENT')
                
                if published_on is not None:
                    # 将UNIX时间戳转换为与Parquet中 'time' 列匹配的字符串格式
                    time_key = datetime.fromtimestamp(published_on).strftime('%Y-%m-%d %H:%M:%S')
                    sentiment_map[time_key] = sentiment

        except (json.JSONDecodeError, KeyError) as e:
            tqdm.write(f"警告: 处理文件 {os.path.basename(file_path)} 时出错: {e}, 已跳过。")
            continue
            
    return sentiment_map

def process_parquet_file(file_path: str):
    """
    处理单个Parquet文件，从原始JSON文件中提取情绪值并添加为新列，然后覆盖保存。
    """
    tqdm.write(f"\n--- 正在处理文件: {os.path.basename(file_path)} ---")
    
    # 1. 读取 Parquet 文件
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        tqdm.write(f"错误: 无法读取 Parquet 文件 {file_path}: {e}")
        return

    # 2. 检查特征是否已存在，如果存在则跳过
    if FEATURE_TO_ADD in df.columns:
        tqdm.write(f"信息: 特征 '{FEATURE_TO_ADD}' 已存在于文件中，跳过。")
        return

    # 3. 根据Parquet文件名确定对应的原始新闻文件夹路径
    folder_name = os.path.splitext(os.path.basename(file_path))[0].replace('_debug', '')
    news_folder_path = os.path.join(NEWS_DATA_DIR, folder_name)

    if not os.path.isdir(news_folder_path):
        tqdm.write(f"警告: 找不到对应的原始新闻目录: {news_folder_path}，跳过文件 {os.path.basename(file_path)}。")
        return

    # 4. 构建时间到情绪值的映射
    tqdm.write(f"正在为 {folder_name} 构建情绪数据映射...")
    sentiment_map = build_sentiment_map(news_folder_path)

    if not sentiment_map:
        tqdm.write(f"警告: 未能从 {news_folder_path} 的JSON文件中构建任何情绪数据，已跳过。")
        return

    # 5. 使用映射将情绪特征添加到DataFrame
    # DataFrame中的 'time' 列是字符串，格式与我们构建的映射的键相同
    tqdm.write(f"正在将情绪特征添加到 {os.path.basename(file_path)}...")
    df[FEATURE_TO_ADD] = df['time'].map(sentiment_map)
    
    # 6. 报告可能存在的缺失值
    missing_count = df[FEATURE_TO_ADD].isnull().sum()
    total_count = len(df)
    if missing_count > 0:
        tqdm.write(f"警告: {missing_count} / {total_count} 条记录未能匹配到情绪值。这可能是因为原始处理中跳过了一些新闻条目。")

    # 7. 保存更新后的DataFrame，覆盖原文件
    try:
        tqdm.write(f"正在保存更新后的文件到: {file_path}")
        df.to_parquet(file_path, index=False)
        tqdm.write("文件保存成功。")
    except Exception as e:
        tqdm.write(f"错误: 保存更新后的 Parquet 文件失败: {e}")

if __name__ == '__main__':
    print("开始向 Parquet 数据集添加 SENTIMENT 特征...")
    
    # 查找所有.parquet文件
    parquet_files = glob.glob(os.path.join(DATASET_DIR, '*.parquet'))
    if not parquet_files:
        print("错误: 在目录下未找到任何 .parquet 文件:", DATASET_DIR)
    else:
        # 过滤掉调试用的json文件
        parquet_files = [f for f in parquet_files if f.endswith('.parquet')]
        # 使用tqdm包装文件处理循环
        for file_path in tqdm(parquet_files, desc="处理 Parquet 文件"):
            process_parquet_file(file_path)

    print("\n--- 所有 Parquet 文件处理完成。 ---") 