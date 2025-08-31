import os
import sys
import json
import glob
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import openai
from tqdm import tqdm
import dotenv
import concurrent.futures

dotenv.load_dotenv()

#
# ----------------- 配置 -----------------
#
# 此脚本位于 crypto/news/strategy1_vector/dataset/ 目录下
# 项目根目录是其上四级
# 您也可以直接提供绝对路径
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
except NameError:
    # 在交互式环境 (如Jupyter) 中, __file__ 未定义, 使用当前工作目录
    # 请确保从项目根目录运行
    PROJECT_ROOT = os.getcwd()

# 将此脚本的目录添加到Python路径中，以便导入cal_return
# 这使得 `from cal_return import ...` 可以正常工作
cal_return_path = os.path.dirname(os.path.abspath(__file__))
if cal_return_path not in sys.path:
    sys.path.append(cal_return_path)
from cal_return import calculate_portfolio_metrics


# --- 全局变量和常量 ---

# !!! 重要 !!!
# 请在此处更改为您存放新闻JSON文件的目录的绝对路径。
# 脚本会递归地搜索此目录下的所有.json文件。
NEWS_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'coindest', 'news')
PROCESS_DATA_DIR = ['20250717']
# PROCESS_DATA_DIR = ['test']
# 输出文件路径
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- 新增：市场特征配置 ---
PRICE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'influxdb', 'main_coins')
FEATURES_TO_ADD = [
    'percent_change_1h',
    'percent_change_24h',
    'percent_change_7d',
    'volume_24h',
    'volume_change_24h'
]
# 用于缓存已加载的价格数据，避免在并行进程中重复读取文件
price_data_cache = {}


# --- 并行处理配置 ---
# 默认使用机器的所有CPU核心，您可以根据需要调整
MAX_WORKERS = os.cpu_count() - 1


# 用于多热编码的类别
CATEGORIES_TYPE = [
    "COMMODITY", "FIAT", "MARKET", "REGULATION", "ASIA", "EXCHANGE",
    "TECHNOLOGY", "FORKS", "BLOCKCHAIN", "PEOPLE", "OTHER"
]
# 创建一个从类别名称到索引的映射，以提高效率
CATEGORY_MAP = {cat: i for i, cat in enumerate(CATEGORIES_TYPE)}


# --- OpenAI Embedding 功能 ---

# 请确保您的OPENAI_API_KEY已设置为环境变量
# 例如: export OPENAI_API_KEY='your_key_here'
try:
    client = openai.OpenAI()
except openai.APIKeyNotFoundError:
    print("错误: OpenAI API 密钥未找到。请设置 OPENAI_API_KEY 环境变量。")
    client = None

def get_embedding(text, model="text-embedding-3-small"):
    """
    使用OpenAI API为给定文本生成嵌入向量。
    """
    if not client:
        return None
    try:
        text = text.replace("\n", " ")
        response = client.embeddings.create(input=[text], model=model)
        return response.data[0].embedding
    except Exception as e:
        print(f"获取嵌入时出错: {e}")
        return None


# --- 新增：市场特征辅助函数 ---
def load_price_data_for_symbol(symbol: str) -> pd.DataFrame:
    """
    为单个代币加载价格数据并使用缓存。
    """
    if symbol in price_data_cache:
        return price_data_cache[symbol]

    search_pattern = os.path.join(PRICE_DATA_DIR, f"{symbol.lower()}_*.csv")
    file_list = glob.glob(search_pattern)

    if not file_list:
        return None

    price_file = file_list[0]
    try:
        df = pd.read_csv(price_file)
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)
        df.sort_index(inplace=True)
        price_data_cache[symbol] = df
        return df
    except Exception as e:
        # 在并行环境中，打印可能交错，但仍然有用
        print(f"加载价格文件 {price_file} 时出错: {e}")
        return None

def get_market_features(target_time: datetime) -> dict:
    """
    获取指定时间的市场特征（目前以BTC为代表）。
    """
    # **重要**: 这是一个简化，在实际应用中可能需要更复杂的逻辑来关联新闻和资产。
    symbol_to_lookup = 'BTC'
    
    price_df = load_price_data_for_symbol(symbol_to_lookup)
    
    if price_df is None:
        return {feature: np.nan for feature in FEATURES_TO_ADD}

    try:
        # 使用asof在新闻发布时间点或之前找到最近的数据点
        features = price_df.asof(target_time)[FEATURES_TO_ADD]
        return features.to_dict()
    except (KeyError, TypeError):
        # 如果找不到匹配的特征或时间戳
        return {feature: np.nan for feature in FEATURES_TO_ADD}


# --- 数据处理函数 ---

def format_news_item(news_item):
    """
    处理单个新闻条目，提取和生成所有需要的字段。
    如果任何关键步骤失败，则返回 None。
    """
    # 1. 提取时间并格式化
    published_on_ts = news_item.get('PUBLISHED_ON')
    if not published_on_ts:
        return None
    dt_object = datetime.fromtimestamp(published_on_ts)
    time_formatted = dt_object.strftime('%Y-%m-%d %H:%M:%S')

    # 2. 提取新闻文本和情绪
    news_text = news_item.get('BODY', '')
    if not news_text:
        return None
    sentiment = news_item.get('SENTIMENT')

    # 3. 根据规则调整时间，为计算指标做准备
    if dt_object.second < 30:
        target_dt = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=1)
    else:
        target_dt = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=2)
    time_str_for_metrics = target_dt.strftime("%Y-%m-%d %H:%M")

    # 调用函数计算z-score，并处理可能的错误
    try:
        # calculate_portfolio_metrics 被设计为在出错时打印信息并返回None或(nan, nan)
        metrics = calculate_portfolio_metrics(time_str_for_metrics)
        if metrics is None or len(metrics) != 2:
            # print(f"信息: 跳过新闻 {time_formatted}，因为无法计算指标。")
            return None
        
        z_1h, z_8h = metrics
        # 检查返回的是否是NaN
        if np.isnan(z_1h) or np.isnan(z_8h):
            # print(f"信息: 跳过新闻 {time_formatted}，因为指标为NaN。")
            return None
    except Exception as e:
        # 捕获calculate_portfolio_metrics内部未预料到的异常
        print(f"错误: 为新闻 {time_formatted} 计算指标时发生异常: {e}")
        return None

    # 新增步骤：获取市场特征
    market_features = get_market_features(dt_object)

    # 4. 计算z-score的符号
    sign_1h = int(np.sign(z_1h))
    sign_8h = int(np.sign(z_8h))

    # 5. 生成新闻向量 (Embedding)
    news_vector = get_embedding(news_text)
    if news_vector is None:
        # print(f"警告: 跳过新闻 {time_formatted}，因为无法生成嵌入。")
        return None

    # 6. 生成类别的多热编码向量
    multi_hot_categories = [0] * len(CATEGORIES_TYPE)
    for cat_data in news_item.get('CATEGORY_DATA', []):
        cat_name = cat_data.get('CATEGORY')
        if cat_name in CATEGORY_MAP:
            multi_hot_categories[CATEGORY_MAP[cat_name]] = 1

    # 整合所有数据
    record = {
        "time": time_formatted,
        "news_text": news_text,
        "news_vector": news_vector,
        "categories": multi_hot_categories,
        "sign_1h": sign_1h,
        "z_1h": z_1h,
        "sign_8h": sign_8h,
        "z_8h": z_8h,
        "sentiment": sentiment,
    }
    # 将市场特征添加到记录中
    record.update(market_features)
    
    return record


def process_single_file(file_path):
    """
    处理单个JSON文件，此函数将在单独的进程中运行。
    
    Returns:
        A tuple: (list_of_all_records_in_file, first_valid_record_in_file)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict):
            news_list = data.get('Data', [])
        elif isinstance(data, list):
            news_list = data
        else:
            # 在多进程中，使用print而不是tqdm.write
            print(f"警告: 文件 {os.path.basename(file_path)} 的根结构不是字典或列表，已跳过。")
            return [], None

        file_records = []
        first_record = None
        for news_item in news_list:
            processed_record = format_news_item(news_item)
            if processed_record:
                file_records.append(processed_record)
                if first_record is None:
                    first_record = processed_record
        return file_records, first_record

    except json.JSONDecodeError:
        print(f"警告: 无法解码 {file_path} 中的JSON。已跳过此文件。")
        return [], None
    except Exception as e:
        print(f"处理文件 {file_path} 时发生未知错误: {e}")
        return [], None


def process_folder(folder_path):
    """
    使用进程池并行处理单个文件夹中的所有JSON文件。
    进度条将按每条处理过的新闻更新。
    """
    json_files = glob.glob(os.path.join(folder_path, '*.json'))
    if not json_files:
        tqdm.write(f"信息: 在目录 {folder_path} 中未找到任何JSON文件。")
        return [], []

    # --- 新增：预扫描以获取总新闻条数 ---
    total_news_items = 0
    tqdm.write("正在预扫描文件以计算新闻总数...")
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # 使用 stream=True 或类似方法可以优化大文件读取，但这里为了简单直接加载
                data = json.load(f)
            if isinstance(data, dict):
                total_news_items += len(data.get('Data', []))
            elif isinstance(data, list):
                total_news_items += len(data)
        except Exception as e:
            tqdm.write(f"警告: 预扫描文件 {os.path.basename(file_path)} 时出错: {e}, 已跳过。")

    if total_news_items == 0:
        tqdm.write(f"信息: 在 {os.path.basename(folder_path)} 的文件中未找到任何新闻条目。")
        return [], []
        
    tqdm.write(f"在 {os.path.basename(folder_path)} 中找到 {len(json_files)} 个文件，共 {total_news_items} 条新闻，开始并行处理...")

    all_records = []
    debug_records = []

    # 使用进程池并行处理文件
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # map会按顺序返回结果
        results_iterator = executor.map(process_single_file, json_files)
        
        # --- 修改：手动管理tqdm进度条 ---
        # 以新闻条目为单位更新，而不是以文件为单位
        with tqdm(total=total_news_items, desc=f"处理 {os.path.basename(folder_path)} 新闻") as pbar:
            for file_records, first_record in results_iterator:
                if file_records:
                    all_records.extend(file_records)
                    # 按该文件实际成功处理的记录数来更新进度条
                    pbar.update(len(file_records))
                if first_record:
                    debug_records.append(first_record)

    return all_records, debug_records


# --- 主执行逻辑 ---

if __name__ == '__main__':
    print("开始数据集创建流程...")

    if not client:
        print("OpenAI client 未初始化，程序退出。")
        sys.exit(1)
        
    # 确保总的输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 使用tqdm包装外层循环，显示整体文件夹处理进度
    for folder_name in tqdm(PROCESS_DATA_DIR, desc="整体进度"):
        folder_path = os.path.join(NEWS_DATA_DIR, folder_name)
        
        if not os.path.isdir(folder_path):
            tqdm.write(f"警告: 目录 {folder_path} 不存在，已跳过。")
            continue

        # 使用tqdm.write来打印信息，避免与进度条冲突
        tqdm.write(f"\n--- 开始处理目录: {folder_name} ---")
        all_records, debug_records = process_folder(folder_path)

        # --- 保存Parquet文件 (包含所有数据) ---
        if all_records:
            df = pd.DataFrame(all_records)

            # 新增步骤: 移除无法找到对应市场特征数据的行
            rows_before = len(df)
            df.dropna(subset=FEATURES_TO_ADD, how='all', inplace=True)
            rows_after = len(df)
            if rows_after < rows_before:
                tqdm.write(f"警告: 移除了 {rows_before - rows_after} 行，因为无法找到对应的市场特征数据。")

            parquet_path = os.path.join(OUTPUT_DIR, f"{folder_name}.parquet")
            try:
                tqdm.write(f"正在将 {len(df)} 条记录保存到 Parquet 文件 (不含新闻正文): {parquet_path}")
                df.drop(columns=['news_text']).to_parquet(parquet_path, index=False)
                tqdm.write(f"成功保存 Parquet 文件。")
            except ImportError:
                tqdm.write("错误: 'pyarrow' 模块未安装，无法保存为Parquet格式。请运行 'pip install pyarrow'。")
            except Exception as e:
                tqdm.write(f"保存到Parquet失败: {e}")
        else:
            tqdm.write(f"目录 {folder_name} 中没有处理任何有效记录。")

        # --- 保存调试用的JSON文件 (每个文件一条) ---
        if debug_records:
            json_path = os.path.join(OUTPUT_DIR, f"{folder_name}_debug.json")
            try:
                tqdm.write(f"正在将 {len(debug_records)} 条调试记录保存到 JSON 文件: {json_path}")
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(debug_records, f, ensure_ascii=False)
                tqdm.write(f"成功保存调试用 JSON 文件。")
            except Exception as e:
                tqdm.write(f"保存调试JSON文件失败: {e}")
    
    print("\n--- 所有指定目录处理完成。 ---")






