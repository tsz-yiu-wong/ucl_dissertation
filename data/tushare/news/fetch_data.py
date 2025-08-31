import tushare as ts
import pandas as pd
import os
from datetime import datetime, timedelta
from calendar import monthrange
import re
import time
from http.client import IncompleteRead
from urllib3.exceptions import ReadTimeoutError
from bs4 import BeautifulSoup
import concurrent.futures
import threading

# 初始化tushare pro接口
pro = ts.pro_api()
"""
# --- Path setup ---
# Get the absolute path of the directory containing the script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Construct the path to the project root (assuming the script is in hk_stock/news)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
# Define the main data output directory
OUTPUT_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'news')
"""
OUTPUT_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

SHORT_NEWS_SOURCE = ['sina', 'wallstreetcn', '10jqka', 'fenghuang', 'cls', 'yicai', 'eastmoney', 'yuncaijing', 'jinrongjie']
LONG_NEWS_SOURCE = ['新浪财经', '华尔街见闻','同花顺', '凤凰财经',  '财联社', '第一财经', '新华网', '中证网', '财新网']

# short news api sample
# news_df = pro.news(src='yicai', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='datetime, title, content, channels')

# long news api sample
# major_news_df = pro.major_news(src='凤凰财经', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='src, pub_time, title, content')

''' Formatting news content '''
def clean_html_content(html_content):
    """
    从HTML内容中提取<p>标签内的纯文本，过滤其他HTML元素
    """
    if not html_content or pd.isna(html_content):
        return ""
    
    try:
        soup = BeautifulSoup(html_content, 'html.parser')
        # 找到所有的<p>标签
        p_tags = soup.find_all('p')
        
        # 提取每个<p>标签的纯文本内容
        text_parts = []
        for p in p_tags:
            # 获取纯文本，自动过滤掉其他HTML元素
            text = p.get_text(strip=True)
            if text:  # 只添加非空文本
                text_parts.append(text)
        
        return " ".join(text_parts)
    except Exception as e:
        print(f"清理HTML内容时出错: {e}")
        return str(html_content)

def normalize_content(text):
    """
    标准化内容，为后续处理（如embedding）做准备
    1. 替换换行符和回车符为空格
    2. 移除多余的连续空格
    """
    if not isinstance(text, str):
        return ""
    text = text.replace('\n', ' ').replace('\r', ' ')
    # 使用正则表达式将多个空格替换为单个空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

''' Deduplication '''
def get_shingles(text, k=5):
    """
    Generates a set of k-grams (shingles) for a given text.
    For Chinese text, character-based shingles are effective.
    """
    if not isinstance(text, str) or len(text) < k:
        return set()
    return {text[i:i+k] for i in range(len(text) - k + 1)}

def jaccard_similarity(set1, set2):
    """
    Computes the Jaccard similarity between two sets.
    """
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union

def similarity_deduplication(df, content_col='content', threshold=0.85, k=5):
    """
    Performs advanced deduplication on a DataFrame based on content similarity
    using Jaccard similarity on k-grams (shingles).
    Assumes the DataFrame is already sorted by a criterion (e.g., time) 
    and keeps the first-occurring item in case of duplicates.
    """
    if df.empty or len(df) < 2:
        return df

    print("🌪️  正在根据相似度进行去重...")
    
    # The DataFrame is already sorted, so we can reset the index to safely iterate
    df_reset = df.reset_index(drop=True)
    
    # Pre-compute shingles for all content to avoid re-computation
    all_shingles = [get_shingles(text, k) for text in df_reset[content_col]]
    
    indices_to_drop = set()
    
    for i in range(len(df_reset)):
        if i in indices_to_drop:
            continue
            
        shingles1 = all_shingles[i]
        content1_len = len(df_reset.loc[i, content_col])

        for j in range(i + 1, len(df_reset)):
            if j in indices_to_drop:
                continue

            content2_len = len(df_reset.loc[j, content_col])
            if content1_len == 0 or content2_len == 0:
                continue
            
            if max(content1_len, content2_len) == 0:
                continue

            # Optimization: if lengths differ by more than the inverse of the threshold, skip
            if abs(content1_len - content2_len) / max(content1_len, content2_len) > (1.0 - threshold):
                continue

            shingles2 = all_shingles[j]
            
            similarity = jaccard_similarity(shingles1, shingles2)
            
            if similarity > threshold:
                indices_to_drop.add(j)
                
    original_count = len(df_reset)
    df_dedup = df_reset.drop(index=list(indices_to_drop))
    dedup_count = original_count - len(df_dedup)

    if dedup_count > 0:
        print(f"✅ 去重完成，通过内容相似度分析删除了 {dedup_count} 条新闻。")
    else:
        print("✅ 去重完成，无相似内容。")
        
    return df_dedup

''' API Request with Retry '''
def _api_request_with_retry(api_func, retries=3, delay=5, **kwargs):
    """
    通用API请求函数，包含自动重试机制。

    Parameters:
    api_func (function): 要调用的Tushare API函数 (例如 pro.news, pro.major_news).
    retries (int): 最大重试次数.
    delay (int): 每次重试之间的延迟秒数.
    **kwargs: 传递给API函数的参数.

    Returns:
    pd.DataFrame: API返回的DataFrame，或者在所有重试失败后返回一个空的DataFrame.
    """
    for i in range(retries):
        try:
            # 直接调用函数并传递关键字参数
            return api_func(**kwargs)
        except (IncompleteRead, ReadTimeoutError, ConnectionError) as e:
            # 捕获特定的网络相关异常
            print(f"    ... 遇到网络错误 ({type(e).__name__})。将在 {delay} 秒后进行第 {i + 1}/{retries} 次重试 ...")
            time.sleep(delay)
        except Exception as e:
            # 捕获其他所有预料之外的异常，记录后不再重试
            print(f"    ... 遇到未知错误: {e}。将不再重试。")
            break 
    
    # 所有重试均失败后
    print(f"    ... 经过 {retries} 次重试后，API调用 '{api_func.__name__}' 仍然失败。")
    return pd.DataFrame() # 返回空DataFrame

''' Thread-safe printer '''
class ThreadSafePrinter:
    def __init__(self):
        self._lock = threading.Lock()
        
    def print(self, *args, **kwargs):
        with self._lock:
            print(*args, **kwargs)

# 创建全局打印器实例
safe_print = ThreadSafePrinter().print

''' Fetch function '''
def fetch_1d_short_news(date):
    """
    获取指定日期的所有 short news 数据

    Parameters:
    date (str): 日期格式，如 '20250701'

    Returns:
    str: 保存的CSV文件路径, or None if failed
    """
    # 1. 日期格式转换
    date_obj = datetime.strptime(date, '%Y%m%d')
    safe_print(f"\n📅 正在获取 {date} 的 short news 数据...")

    all_news_data = []

    # 定义特殊处理的源和其时间分段
    special_sources = {
        'sina': [(0, 10), (10, 16), (16, 24)],
        'wallstreetcn': [(0, 12), (12, 24)]
    }

    # 2. 获取short news数据
    for src in SHORT_NEWS_SOURCE:
        safe_print(f"  📰 {src} :")

        # 检查是否是需要特殊处理的源，否则按全天获取
        time_segments = special_sources.get(src, [(0, 24)])
        
        for start_hour, end_hour_exclusive in time_segments:
            try:
                start_time_str = f"{start_hour:02d}:00:00"
                if end_hour_exclusive == 24:
                    end_time_str = "23:59:59"
                else:
                    end_time_str = f"{end_hour_exclusive - 1:02d}:59:59"

                segment_start = date_obj.strftime(f'%Y-%m-%d {start_time_str}')
                segment_end = date_obj.strftime(f'%Y-%m-%d {end_time_str}')
                
                is_segmented = len(time_segments) > 1

                news_df = _api_request_with_retry(
                    pro.news,
                    src=src,
                    start_date=segment_start,
                    end_date=segment_end,
                    fields='datetime, title, content, channels'
                )

                if not news_df.empty:
                    news_df['src'] = src
                    news_df = news_df[['src', 'datetime', 'title', 'content']]
                    all_news_data.append(news_df)
                    
                    if is_segmented:
                        safe_print(f"    ✅ 获取到 {len(news_df)} 条新闻 ({start_time_str} - {end_time_str})")
                    else:
                        safe_print(f"    ✅ 获取到 {len(news_df)} 条新闻")
                else:
                    if is_segmented:
                        safe_print(f"    👻 无新闻数据 ({start_time_str} - {end_time_str})")
                    else:
                        safe_print(f"    👻 无新闻数据")

            except Exception as e:
                if is_segmented:
                    safe_print(f"    ⚠️  处理 {src} 在时间段 {start_time_str} 的新闻时发生未知错误: {e}")
                else:
                    safe_print(f"    ⚠️  处理 {src} 新闻时发生未知错误: {e}")
                continue

    if not all_news_data:
        safe_print("❌ 未获取到任何 short news 数据")
        return None

    final_df = pd.concat(all_news_data, ignore_index=True)

    # 1. 标准化content列，处理换行符等
    safe_print("✨ 正在标准化新闻内容...")
    final_df['content'] = final_df['content'].apply(normalize_content)
    final_df = final_df[final_df['content'] != ''] # Drop rows with empty content

    # 2. 基于内容相似度进行高级去重
    final_df['datetime'] = pd.to_datetime(final_df['datetime'], format='mixed')
    final_df = final_df.sort_values('datetime')
    final_df = similarity_deduplication(final_df)
    safe_print(f"📊 总共获取到 {len(final_df)} 条 short news")

    # 3. 创建输出目录和文件路径
    year_month = date[:6]
    output_dir = os.path.join(OUTPUT_DATA_DIR, year_month)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{date}_short_news.csv")

    final_df.to_csv(output_path, index=False, encoding='utf-8')
    safe_print(f"💾 Short news 数据已保存到: {output_path}")

    return output_path

def fetch_1d_long_news(date):
    """
    获取指定日期的所有 long news 数据

    Parameters:
    date (str): 日期格式，如 '20250701'

    Returns:
    str: 保存的CSV文件路径, or None if failed
    """
    date_obj = datetime.strptime(date, '%Y%m%d')
    safe_print(f"\n📅 正在获取 {date} 的 long news 数据...")

    all_news_data = []
    
    time_segments = [(0, 8), (8, 12), (12, 16), (16, 20), (20, 24)]

    # 2. 获取long news数据 (按自定义时间段)
    for start_hour, end_hour_exclusive in time_segments:
        try:
            start_time_str = f"{start_hour:02d}:00:00"
            
            if end_hour_exclusive == 24:
                end_time_str = "23:59:59"
            else:
                end_time_str = f"{end_hour_exclusive - 1:02d}:59:59"

            segment_start = date_obj.strftime(f'%Y-%m-%d {start_time_str}')
            segment_end = date_obj.strftime(f'%Y-%m-%d {end_time_str}')

            safe_print(f"  📰 {start_time_str} - {end_time_str}:")

            major_news_df = _api_request_with_retry(
                pro.major_news,
                start_date=segment_start,
                end_date=segment_end,
                fields='src, pub_time, title, content'
            )

            if not major_news_df.empty:
                major_news_df = major_news_df.rename(columns={'pub_time': 'datetime'})
                major_news_df['content'] = major_news_df['content'].apply(clean_html_content)
                major_news_df = major_news_df[['src', 'datetime', 'title', 'content']]
                all_news_data.append(major_news_df)
                safe_print(f"    ✅ 获取到 {len(major_news_df)} 条新闻")
            else:
                safe_print(f"    👻 无新闻数据 ({start_time_str} - {end_time_str})")

        except Exception as e:
            safe_print(f"    ⚠️  处理时间段 {start_time_str}-{end_time_str} 新闻时发生未知错误: {e}")
            continue

    if not all_news_data:
        safe_print("❌ 未获取到任何 long news 数据")
        return None

    final_df = pd.concat(all_news_data, ignore_index=True)

    # 1. 标准化content列，处理换行符等
    safe_print("✨ 正在标准化新闻内容...")
    final_df['content'] = final_df['content'].apply(normalize_content)
    final_df = final_df[final_df['content'] != '']  # Drop rows with empty content

    # 2. 基于内容相似度进行高级去重
    final_df['datetime'] = pd.to_datetime(final_df['datetime'], format='mixed')
    final_df = final_df.sort_values('datetime')
    final_df = similarity_deduplication(final_df)
    safe_print(f"📊 总共获取到 {len(final_df)} 条 long news")

    # 3. 创建输出目录和文件路径
    year_month = date[:6]
    output_dir = os.path.join(OUTPUT_DATA_DIR, year_month)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{date}_long_news.csv")

    final_df.to_csv(output_path, index=False, encoding='utf-8')
    safe_print(f"💾 Long news 数据已保存到: {output_path}")

    return output_path

''' Main function '''
def fetch_1d_news(date):
    fetch_1d_short_news(date)
    fetch_1d_long_news(date)

def fetch_1m_news(year_month_str, max_workers=10):
    """
    获取指定月份整月的新闻数据。

    Parameters:
    year_month_str (str): 目标月份，格式 'YYYYMM'
    max_workers (int): a number of threads
    """
    safe_print(f"\n🗓️  开始获取 {year_month_str} 月份的新闻数据 (使用 {max_workers} 个线程)...")
    try:
        # 从输入字符串解析年份和月份
        year = int(year_month_str[:4])
        month = int(year_month_str[4:6])

        # 获取该月的天数
        _, num_days = monthrange(year, month)

        # 创建日期字符串列表
        dates_to_fetch = [f"{year:04d}{month:02d}{day:02d}" for day in range(1, num_days + 1)]

        # 使用ThreadPoolExecutor进行并发处理
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务
            future_to_date = {executor.submit(fetch_1d_news, date_str): date_str for date_str in dates_to_fetch}
            
            for future in concurrent.futures.as_completed(future_to_date):
                date_str = future_to_date[future]
                try:
                    # 获取任务结果（如果有的话），这也会重新引发在任务中发生的异常
                    future.result() 
                    safe_print(f"\n✅ 完成获取 {date_str} 的数据。")
                except Exception as exc:
                    safe_print(f"\n❌ 获取 {date_str} 数据时产生错误: {exc}")
        
        safe_print(f"\n🎉 完成获取 {year_month_str} 月份的新闻数据。")

    except Exception as e:
        safe_print(f"\n⚠️  获取 {year_month_str} 月份新闻数据时发生错误: {e}")


def fetch_1y_news(year_str, max_workers=10):
    """
    获取指定年份整年的新闻数据。

    Parameters:
    year_str (str): 目标年份，格式 'YYYY'
    max_workers (int): a number of threads
    """
    safe_print(f"\n🗓️  开始获取 {year_str} 年份的新闻数据...")
    try:
        # 从输入字符串解析年份
        year = int(year_str)

        # 遍历该年的每一个月
        for month in range(1, 13):
            # 构建 YYYYMM 格式的字符串
            month_str = f"{year:04d}{month:02d}"
            safe_print(f"\n--- ▶️  开始处理 {year}年{month:02d}月 ---")
            fetch_1m_news(month_str, max_workers=max_workers)
            safe_print(f"\n--- ✅ 完成处理 {year}年{month:02d}月 ---\n")

        safe_print(f"\n🎉 完成获取 {year_str} 年份的新闻数据。")

    except Exception as e:
        safe_print(f"\n⚠️  获取 {year_str} 年份新闻数据时发生错误: {e}")


if __name__ == "__main__":
    # --- 测试 fetch_1d_news ---
    #fetch_1d_news('20250701')
    #fetch_1d_news('20250702')

    # --- 测试 fetch_1m_news ---
    #fetch_1m_news('202506') # 使用10个线程
    #fetch_1m_news('202505')
    #fetch_1m_news('202504') # 使用默认5个线程
    #fetch_1m_news('202503')
    #fetch_1m_news('202502')
    #fetch_1m_news('202501')

    # --- 测试 fetch_1y_news ---
    fetch_1y_news('2024') # 使用8个线程