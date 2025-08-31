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

# --- 全局变量和常量 ---
NEWS_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'coindest', 'news')
PROCESS_DATA_DIR = ['20250717']
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- 市场与价格数据路径 ---
WEEKLY_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'data/influxdb/weekly_weights.csv')
PRICE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data/influxdb/main_coins')
MARKET_FEATURES_SYMBOL = 'BTC' # 使用BTC作为市场整体特征的代表

# --- 要添加的特征列表 ---
FEATURES_TO_ADD = [
    'percent_change_1h', 'percent_change_24h', 'percent_change_7d',
    'volume_24h', 'volume_change_24h'
]

# --- 并行处理配置 ---
MAX_WORKERS = os.cpu_count() - 1

# --- 类别配置 ---
CATEGORIES_TYPE = [
    "COMMODITY", "FIAT", "MARKET", "REGULATION", "ASIA", "EXCHANGE",
    "TECHNOLOGY", "FORKS", "BLOCKCHAIN", "PEOPLE", "OTHER"
]
CATEGORY_MAP = {cat: i for i, cat in enumerate(CATEGORIES_TYPE)}

# --- OpenAI Embedding 功能 ---
try:
    client = openai.OpenAI()
except openai.APIKeyNotFoundError:
    print("错误: OpenAI API 密钥未找到。请设置 OPENAI_API_KEY 环境变量。")
    client = None

def get_embedding(text, model="text-embedding-3-small"):
    if not client: return None
    try:
        text = text.replace("\n", " ")
        response = client.embeddings.create(input=[text], model=model)
        return response.data[0].embedding
    except Exception as e:
        print(f"获取嵌入时出错: {e}")
        return None

#
# ----------------- 数据预加载函数 (重构核心) -----------------
#
def preload_all_data():
    """在主进程中一次性加载所有需要的文件数据"""
    # 1. 加载周度权重
    tqdm.write("--- 开始预加载所有数据 ---")
    try:
        weights_df = pd.read_csv(WEEKLY_WEIGHTS_PATH)
        weights_df['week_start'] = pd.to_datetime(weights_df['week_start'], format='%Y-%m-%d')
        tqdm.write(f"成功加载权重文件: {WEEKLY_WEIGHTS_PATH}")
    except FileNotFoundError:
        tqdm.write(f"错误: 权重文件未找到于 {WEEKLY_WEIGHTS_PATH}")
        return None, None, None

    # 2. 加载所有代币的价格数据
    all_symbols = weights_df['symbol'].unique()
    prices_dfs = {}
    with tqdm(total=len(all_symbols), desc="预加载价格数据") as pbar:
        for symbol in all_symbols:
            search_pattern = os.path.join(PRICE_DATA_DIR, f"{symbol.lower()}_*.csv")
            file_list = glob.glob(search_pattern)
            if file_list:
                try:
                    df = pd.read_csv(file_list[0])
                    df['time'] = pd.to_datetime(df['time'])
                    df.set_index('time', inplace=True)
                    df.sort_index(inplace=True)
                    prices_dfs[symbol] = df
                except Exception as e:
                    tqdm.write(f"警告: 加载价格文件 {file_list[0]} 时出错: {e}")
            pbar.update(1)
    tqdm.write(f"成功预加载 {len(prices_dfs)} 个代币的价格数据。")

    # 3. 单独加载市场特征数据 (BTC)
    market_features_df = prices_dfs.get(MARKET_FEATURES_SYMBOL)
    if market_features_df is not None:
         tqdm.write(f"成功加载 {MARKET_FEATURES_SYMBOL} 作为市场特征数据源。")
    else:
        tqdm.write(f"警告: 找不到代表市场特征的代币 {MARKET_FEATURES_SYMBOL} 的价格数据。")

    tqdm.write("--- 数据预加载完成 ---")
    return weights_df, prices_dfs, market_features_df

#
# ----------------- 计算逻辑 (重构核心) -----------------
#
def get_portfolio_price(target_time: datetime, weights_df: pd.DataFrame, prices_dfs: dict) -> float:
    portfolio_price = 0.0
    for _, row in weights_df.iterrows():
        symbol, weight = row['symbol'], row['capped_and_normalized_weight']
        if symbol not in prices_dfs: continue
        price_df = prices_dfs[symbol]
        try:
            price = price_df.asof(target_time)['price_usd']
            if pd.isna(price): return np.nan
            portfolio_price += weight * price
        except (KeyError, TypeError):
            return np.nan
    return portfolio_price if portfolio_price > 0 else np.nan

def calculate_portfolio_metrics_preloaded(t: datetime, weights_df: pd.DataFrame, prices_dfs: dict):
    """使用预加载的数据计算z-score"""
    # 1. 获取适用于当前时间的权重
    relevant_weights = weights_df[weights_df['week_start'] <= t]
    if relevant_weights.empty: return None, None
    latest_week_start = relevant_weights['week_start'].max()
    current_weights = relevant_weights[relevant_weights['week_start'] == latest_week_start]

    # 2. 计算 P(t), P(t+1h), P(t+8h)
    p_t = get_portfolio_price(t, current_weights, prices_dfs)
    p_t_1h = get_portfolio_price(t + timedelta(hours=1), current_weights, prices_dfs)
    p_t_8h = get_portfolio_price(t + timedelta(hours=8), current_weights, prices_dfs)

    if any(pd.isna(p) for p in [p_t, p_t_1h, p_t_8h]): return None, None

    # 3. 计算收益
    r_t_1h = (p_t_1h / p_t) - 1
    r_t_8h = (p_t_8h / p_t) - 1

    # 4. 计算滚动指标
    start_rolling_window = t - timedelta(days=7)
    time_series_hourly = pd.date_range(start=start_rolling_window, end=t, freq='h')
    portfolio_prices_hourly = [get_portfolio_price(ts, current_weights, prices_dfs) for ts in time_series_hourly]
    price_series = pd.Series(data=portfolio_prices_hourly, index=time_series_hourly).dropna()

    if len(price_series) < 10: return None, None

    returns_1h = price_series.pct_change(periods=1).dropna()
    returns_8h = price_series.pct_change(periods=8).dropna()
    
    mu_1h, sigma_1h = returns_1h.mean(), returns_1h.std()
    mu_8h, sigma_8h = returns_8h.mean(), returns_8h.std()

    if sigma_1h == 0 or sigma_8h == 0: return None, None
        
    z_t_1h = (r_t_1h - mu_1h) / sigma_1h
    z_t_8h = (r_t_8h - mu_8h) / sigma_8h
    
    return z_t_1h, z_t_8h

#
# ----------------- 并行处理任务 (重构核心) -----------------
#
def process_task(task: dict):
    """
    处理单个任务单元。此函数在并行进程中运行，不执行任何IO。
    """
    news_item = task['news_item']
    weights_df = task['weights_df']
    prices_dfs = task['prices_dfs']
    market_features_df = task['market_features_df']

    # 1. 提取时间、文本和情绪
    published_on_ts = news_item.get('PUBLISHED_ON')
    news_text = news_item.get('BODY', '')
    if not published_on_ts or not news_text: return None
    
    dt_object = datetime.fromtimestamp(published_on_ts)
    time_formatted = dt_object.strftime('%Y-%m-%d %H:%M:%S')
    sentiment = news_item.get('SENTIMENT')

    # 2. 计算z-score
    if dt_object.second < 30:
        target_dt = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=1)
    else:
        target_dt = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=2)
    
    metrics = calculate_portfolio_metrics_preloaded(target_dt, weights_df, prices_dfs)
    if metrics is None or metrics[0] is None or np.isnan(metrics[0]) or np.isnan(metrics[1]):
        return None
    z_1h, z_8h = metrics

    # 3. 获取市场特征
    market_features = {f: np.nan for f in FEATURES_TO_ADD}
    if market_features_df is not None:
        try:
            features = market_features_df.asof(dt_object)[FEATURES_TO_ADD]
            market_features = features.to_dict()
        except (KeyError, TypeError):
            pass # 保留为NaN

    # 4. 生成新闻向量
    news_vector = get_embedding(news_text)
    if news_vector is None: return None

    # 5. 生成类别向量
    multi_hot_categories = [0] * len(CATEGORIES_TYPE)
    for cat_data in news_item.get('CATEGORY_DATA', []):
        cat_name = cat_data.get('CATEGORY')
        if cat_name in CATEGORY_MAP:
            multi_hot_categories[CATEGORY_MAP[cat_name]] = 1

    # 6. 整合所有数据
    record = {
        "time": time_formatted, "news_vector": news_vector, "categories": multi_hot_categories,
        "sign_1h": int(np.sign(z_1h)), "z_1h": z_1h,
        "sign_8h": int(np.sign(z_8h)), "z_8h": z_8h,
        "sentiment": sentiment,
    }
    record.update(market_features)
    return record


def process_folder(folder_path, weights_df, prices_dfs, market_features_df):
    """
    准备任务并使用进程池并行处理。
    """
    json_files = glob.glob(os.path.join(folder_path, '*.json'))
    if not json_files:
        tqdm.write(f"信息: 在目录 {folder_path} 中未找到任何JSON文件。")
        return [], []

    # --- 1. 创建任务列表 ---
    tasks = []
    tqdm.write("正在创建任务列表...")
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f: data = json.load(f)
            news_list = data.get('Data', []) if isinstance(data, dict) else data if isinstance(data, list) else []
            for news_item in news_list:
                tasks.append({
                    'news_item': news_item,
                    'weights_df': weights_df,
                    'prices_dfs': prices_dfs,
                    'market_features_df': market_features_df
                })
        except Exception as e:
            tqdm.write(f"警告: 准备任务时读取文件 {os.path.basename(file_path)} 出错: {e}")
    
    if not tasks:
        tqdm.write(f"信息: 在 {os.path.basename(folder_path)} 的文件中未找到任何新闻条目。")
        return [], []

    tqdm.write(f"在 {os.path.basename(folder_path)} 中找到 {len(json_files)} 个文件，共 {len(tasks)} 条新闻，开始并行处理...")

    all_records = []
    debug_records = []

    # --- 2. 并行处理 ---
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results_iterator = executor.map(process_task, tasks)
        
        with tqdm(total=len(tasks), desc=f"处理 {os.path.basename(folder_path)} 新闻") as pbar:
            for result in results_iterator:
                if result:
                    all_records.append(result)
                    # 仅为调试文件添加第一条成功处理的记录
                    if len(debug_records) < len(json_files) and result['time'] not in [d['time'] for d in debug_records]:
                         debug_records.append(result)
                pbar.update(1)

    return all_records, debug_records

#
# ----------------- 主执行逻辑 -----------------
#
if __name__ == '__main__':
    print("开始数据集创建流程...")

    if not client:
        print("OpenAI client 未初始化，程序退出。")
        sys.exit(1)
    
    # --- 1. 预加载所有数据 ---
    weights_df, prices_dfs, market_features_df = preload_all_data()
    if weights_df is None or not prices_dfs:
        print("错误: 数据预加载失败，无法继续。请检查文件路径和内容。")
        sys.exit(1)
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 2. 按文件夹处理 ---
    for folder_name in tqdm(PROCESS_DATA_DIR, desc="整体进度"):
        folder_path = os.path.join(NEWS_DATA_DIR, folder_name)
        
        if not os.path.isdir(folder_path):
            tqdm.write(f"警告: 目录 {folder_path} 不存在，已跳过。")
            continue

        tqdm.write(f"\n--- 开始处理目录: {folder_name} ---")
        # 传递预加载的数据
        all_records, debug_records = process_folder(folder_path, weights_df, prices_dfs, market_features_df)

        # --- 3. 保存结果 ---
        if all_records:
            df = pd.DataFrame(all_records)
            # 移除特征获取失败的行 (以防万一)
            df.dropna(subset=FEATURES_TO_ADD, how='all', inplace=True)
            
            # 保存Parquet
            parquet_path = os.path.join(OUTPUT_DIR, f"{folder_name}.parquet")
            try:
                tqdm.write(f"正在将 {len(df)} 条记录保存到 Parquet 文件 (不含新闻正文): {parquet_path}")
                # 为了节省空间，不保存原始新闻文本
                df.drop(columns=['news_text'] if 'news_text' in df.columns else []).to_parquet(parquet_path, index=False)
                tqdm.write(f"成功保存 Parquet 文件。")
            except Exception as e:
                tqdm.write(f"保存到Parquet失败: {e}")
        else:
            tqdm.write(f"目录 {folder_name} 中没有处理任何有效记录。")

        if debug_records:
            json_path = os.path.join(OUTPUT_DIR, f"{folder_name}_debug.json")
            try:
                tqdm.write(f"正在将 {len(debug_records)} 条调试记录保存到 JSON 文件: {json_path}")
                # 转换 news_vector 为 list
                for r in debug_records: r['news_vector'] = list(r['news_vector'])
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump(debug_records, f, ensure_ascii=False, indent=2)
                tqdm.write(f"成功保存调试用 JSON 文件。")
            except Exception as e:
                tqdm.write(f"保存调试JSON文件失败: {e}")
    
    print("\n--- 所有指定目录处理完成。 ---")






