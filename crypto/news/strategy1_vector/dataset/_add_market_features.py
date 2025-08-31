import os
import glob
import pandas as pd
from tqdm import tqdm
import numpy as np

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
# 分钟级价格数据所在的目录 (包含新特征)
PRICE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'influxdb', 'main_coins')

# --- 要添加的特征列表 ---
FEATURES_TO_ADD = [
    'percent_change_1h',
    'percent_change_24h',
    'percent_change_7d',
    'volume_24h',
    'volume_change_24h'
]

# 用于缓存已加载的价格数据，避免重复读取文件
price_data_cache = {}

def load_price_data_for_symbol(symbol: str) -> pd.DataFrame:
    """
    为单个代币加载价格数据。
    使用缓存避免重复IO。
    """
    if symbol in price_data_cache:
        return price_data_cache[symbol]

    search_pattern = os.path.join(PRICE_DATA_DIR, f"{symbol.lower()}_*.csv")
    file_list = glob.glob(search_pattern)

    if not file_list:
        # print(f"警告: 找不到代币 {symbol} 的价格文件。")
        return None

    price_file = file_list[0]
    try:
        df = pd.read_csv(price_file)
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)
        # 确保数据按时间排序
        df.sort_index(inplace=True)
        price_data_cache[symbol] = df
        return df
    except Exception as e:
        print(f"加载或处理文件 {price_file} 时出错: {e}")
        return None

def get_features_for_row(row: pd.Series) -> pd.Series:
    """
    为数据集中的单行记录，根据其时间戳和关联的代币，获取所需的特征。
    """
    target_time = row['time']
    # 假设 'news_vector' 存在，并且我们可以从中推断出关联的代币
    # 这里我们做一个简化假设：每个新闻条目与一个或多个代币相关。
    # 我们需要一种方法来确定这个关联。
    # 
    # 在当前数据结构下，我们没有直接的 news -> symbol 的映射。
    # 一个合理的策略是：假设新闻对整个市场有影响，
    # 我们用一个有代表性的资产（如BTC）或者投资组合的平均特征来填充。
    # 这里我们使用BTC作为代表。
    #
    # **重要**: 这是一个简化，在实际应用中可能需要更复杂的逻辑来关联新闻和资产。
    symbol_to_lookup = 'BTC'
    
    price_df = load_price_data_for_symbol(symbol_to_lookup)
    
    if price_df is None:
        return pd.Series([np.nan] * len(FEATURES_TO_ADD), index=FEATURES_TO_ADD)

    try:
        # 使用asof在新闻发布时间点或之前找到最近的数据点
        features = price_df.asof(target_time)[FEATURES_TO_ADD]
        return features
    except (KeyError, TypeError):
        # 如果找不到匹配的特征或时间戳
        return pd.Series([np.nan] * len(FEATURES_TO_ADD), index=FEATURES_TO_ADD)

def process_parquet_file(file_path: str):
    """
    处理单个Parquet文件，添加新特征并覆盖保存。
    """
    tqdm.write(f"\n--- 正在处理文件: {os.path.basename(file_path)} ---")
    try:
        df = pd.read_parquet(file_path)
    except Exception as e:
        tqdm.write(f"错误: 无法读取 Parquet 文件 {file_path}: {e}")
        return

    # 检查是否已经包含所有新特征，如果已包含则跳过
    if all(col in df.columns for col in FEATURES_TO_ADD):
        tqdm.write("信息: 所有新特征已存在于文件中，跳过。")
        return

    # 将 'time' 列转换为 datetime 对象
    df['time'] = pd.to_datetime(df['time'])
    
    # 使用tqdm来显示行处理进度
    tqdm.pandas(desc=f"为 {os.path.basename(file_path)} 添加特征")
    
    # 应用函数为每一行获取新特征
    new_features_df = df.progress_apply(get_features_for_row, axis=1)

    # 将新特征合并回原始DataFrame
    df_updated = pd.concat([df, new_features_df], axis=1)

    # 检查并删除可能因特征获取失败而产生的全为NaN的行
    rows_before = len(df_updated)
    df_updated.dropna(subset=FEATURES_TO_ADD, how='all', inplace=True)
    rows_after = len(df_updated)
    if rows_after < rows_before:
        tqdm.write(f"警告: 移除了 {rows_before - rows_after} 行，因为无法找到对应的特征数据。")

    # 保存更新后的DataFrame，覆盖原文件
    try:
        tqdm.write(f"正在保存更新后的文件到: {file_path}")
        df_updated.to_parquet(file_path, index=False)
        tqdm.write("文件保存成功。")
    except Exception as e:
        tqdm.write(f"错误: 保存更新后的 Parquet 文件失败: {e}")

if __name__ == '__main__':
    print("开始向 Parquet 数据集添加新特征...")
    
    # 查找所有.parquet文件
    parquet_files = glob.glob(os.path.join(DATASET_DIR, '*.parquet'))
    if not parquet_files:
        print("错误: 在目录下未找到任何 .parquet 文件:", DATASET_DIR)
    else:
        # 使用tqdm包装文件处理循环
        for file_path in tqdm(parquet_files, desc="处理 Parquet 文件"):
            process_parquet_file(file_path)

    print("\n--- 所有 Parquet 文件处理完成。 ---") 