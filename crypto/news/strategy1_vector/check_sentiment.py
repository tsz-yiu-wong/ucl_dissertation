import os
import json
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import multiprocessing
from tqdm import tqdm
from functools import partial

# 假设 cal_return.py 在同一目录下
# 它包含了计算投资组合价格所需的函数
from cal_return import load_price_data, get_portfolio_price

# ----------------- 配置 -----------------
try:
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
except NameError:
    # 在交互式环境 (如Jupyter) 中, __file__ 未定义, 使用当前工作目录
    PROJECT_ROOT = os.getcwd()

# 包含新闻数据文件夹 (例如 "20250608") 的目录
NEWS_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'coindest', 'news')

# 需要处理的文件夹列表
PROCESS_DATA_DIR = ["20250608", "20250615", "20250622", "20250629", "20250706"]
#PROCESS_DATA_DIR = ["20250608"]
# 输出CSV文件的路径
OUTPUT_CSV_PATH = os.path.join(NEWS_DATA_DIR, 'check_sentiment_results.csv')

# 权重文件的路径 (用于预加载代币符号)
WEEKLY_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'data/influxdb/weekly_weights.csv')


def get_weights_for_date_from_df(target_date: datetime, all_weights_df: pd.DataFrame) -> pd.DataFrame:
    """
    从预加载的权重DataFrame中获取特定日期的投资组合权重，以避免重复读取文件。
    """
    relevant_weights = all_weights_df[all_weights_df['week_start'] <= target_date]
    if relevant_weights.empty:
        return None
    latest_week_start = relevant_weights['week_start'].max()
    return relevant_weights[relevant_weights['week_start'] == latest_week_start]


def process_file(file_path: str, prices_dfs: dict, all_weights_df: pd.DataFrame) -> list:
    """
    处理单个新闻JSON文件的函数，供多进程工作池调用。
    """
    results = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            news_items = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"警告: 无法解析或读取文件 {file_path}: {e}")
        return []

    for news in news_items:
        published_on_ts = news.get('PUBLISHED_ON')
        sentiment = news.get('SENTIMENT')
        if not published_on_ts or sentiment is None:
            continue

        news_time = datetime.fromtimestamp(published_on_ts)

        if news_time.second < 30:
            buy_time = (news_time + timedelta(minutes=1)).replace(second=0, microsecond=0)
        else:
            buy_time = (news_time + timedelta(minutes=2)).replace(second=0, microsecond=0)
        sold_time = buy_time + timedelta(hours=8)

        weights_df = get_weights_for_date_from_df(news_time, all_weights_df)
        if weights_df is None or weights_df.empty:
            continue

        buy_price = get_portfolio_price(buy_time, weights_df, prices_dfs)
        sold_price = get_portfolio_price(sold_time, weights_df, prices_dfs)

        if pd.isna(buy_price) or pd.isna(sold_price):
            continue

        results.append({
            'time': news_time.strftime('%Y-%m-%d %H:%M:%S'),
            'sentiment': sentiment,
            'buy_time': buy_time.strftime('%Y-%m-%d %H:%M:%S'),
            'buy_price': buy_price,
            'sold_time': sold_time.strftime('%Y-%m-%d %H:%M:%S'),
            'sold_price': sold_price
        })
    return results


def create_sentiment_dataset():
    """
    主函数：使用多进程处理新闻，计算买入/卖出时间和价格，并保存到CSV文件。
    """
    print("开始处理新闻数据...")
    print("步骤 1/4: 预加载所有代币的价格和权重数据...")
    try:
        all_weights_df = pd.read_csv(WEEKLY_WEIGHTS_PATH)
        all_weights_df['week_start'] = pd.to_datetime(all_weights_df['week_start'])
        all_symbols = all_weights_df['symbol'].unique().tolist()
        prices_dfs = load_price_data(all_symbols)
        if not prices_dfs:
            print("错误：未能加载任何价格数据。")
            return
        print(f"成功加载了 {len(prices_dfs)} 个代币的价格数据和权重数据。")
    except FileNotFoundError as e:
        print(f"错误: 关键文件未找到: {e}")
        return
    except Exception as e:
        print(f"预加载数据时发生未知错误: {e}")
        return

    print("步骤 2/4: 收集所有需要处理的新闻文件...")
    file_paths = []
    for week_dir in PROCESS_DATA_DIR:
        week_path = os.path.join(NEWS_DATA_DIR, week_dir)
        if not os.path.isdir(week_path):
            print(f"警告: 目录 {week_path} 不存在，已跳过。")
            continue
        for filename in os.listdir(week_path):
            if filename.endswith('.json'):
                file_paths.append(os.path.join(week_path, filename))

    if not file_paths:
        print("错误：在指定目录中没有找到任何 .json 文件。")
        return
    print(f"发现 {len(file_paths)} 个新闻文件需要处理。")

    print("步骤 3/4: 使用所有CPU核心并行处理文件...")
    worker_func = partial(process_file, prices_dfs=prices_dfs, all_weights_df=all_weights_df)
    
    final_results = []
    # 使用 multiprocessing.Pool 来并行化处理
    # 使用 imap_unordered 以便在任务完成时立即处理结果，并配合tqdm显示进度
    with multiprocessing.Pool() as pool:
        with tqdm(total=len(file_paths), desc="文件处理进度") as pbar:
            for result_list in pool.imap_unordered(worker_func, file_paths):
                if result_list:
                    final_results.extend(result_list)
                pbar.update(1)

    processed_news_count = len(final_results)
    print(f"数据处理完成。成功处理了 {processed_news_count} 条新闻。")

    if not final_results:
        print("没有可写入的数据，已终止。")
        return

    print(f"步骤 4/4: 将结果保存到 {OUTPUT_CSV_PATH}...")
    try:
        results_df = pd.DataFrame(final_results)
        
        # 增加 'sign' 字段
        results_df['sign'] = np.where(results_df['sold_price'] >= results_df['buy_price'], 1, 0)
        
        results_df.to_csv(OUTPUT_CSV_PATH, index=False)
        print(f"\n成功生成数据集！文件保存在: {OUTPUT_CSV_PATH}")

        # --- 数据统计 ---
        total_count = len(results_df)
        if total_count > 0:
            positive_and_win = len(results_df[(results_df['sentiment'] == 'POSITIVE') & (results_df['sign'] == 1)])
            negative_and_loss = len(results_df[(results_df['sentiment'] == 'NEGATIVE') & (results_df['sign'] == 0)])
            
            print("\n--- 情绪与价格关联统计 ---")
            print(f"总记录数: {total_count}")
            print(f"情绪为 POSITIVE 且 sign 为 1 的数量: {positive_and_win} (占比: {positive_and_win / total_count:.2%})")
            print(f"情绪为 NEGATIVE 且 sign 为 0 的数量: {negative_and_loss} (占比: {negative_and_loss / total_count:.2%})")

    except Exception as e:
        print(f"将结果写入文件或进行统计时出错: {e}")


if __name__ == '__main__':
    create_sentiment_dataset()










