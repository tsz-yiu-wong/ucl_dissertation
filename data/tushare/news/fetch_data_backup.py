import tushare as ts
import pandas as pd
import os
from datetime import datetime, timedelta
import re
from bs4 import BeautifulSoup

# 初始化tushare pro接口
pro = ts.pro_api()

# --- Path setup ---
# Get the absolute path of the directory containing the script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Construct the path to the project root (assuming the script is in hk_stock/news)
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
# Define the main data output directory
OUTPUT_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'news')

SHORT_NEWS_SOURCE = ['sina', 'wallstreetcn', '10jqka', 'fenghuang', 'cls', 'yicai', 'eastmoney', 'yuncaijing', 'jinrongjie']
LONG_NEWS_SOURCE = ['新浪财经', '华尔街见闻','同花顺', '凤凰财经',  '财联社', '第一财经', '新华网', '中证网', '财新网']

# short news api sample
# news_df = pro.news(src='yicai', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='datetime, title, content, channels')

# long news api sample
# major_news_df = pro.major_news(src='凤凰财经', start_date='2025-07-02 00:00:00', end_date='2025-07-03 00:00:00', fields='src, pub_time, title, content')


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
    start_date = date_obj.strftime('%Y-%m-%d 00:00:00')
    end_date = date_obj.strftime('%Y-%m-%d 23:59:59')

    print(f"正在获取 {date} 的 short news 数据...")
    print(f"时间范围: {start_date} 到 {end_date}")

    all_news_data = []

    # 2. 获取short news数据
    for src in SHORT_NEWS_SOURCE:
        try:
            print(f"  获取 {src} 的新闻...")
            news_df = pro.news(
                src=src,
                start_date=start_date,
                end_date=end_date,
                fields='datetime, title, content, channels'
            )

            if not news_df.empty:
                news_df['src'] = src
                news_df = news_df[['src', 'datetime', 'title', 'content']]
                all_news_data.append(news_df)
                print(f"    获取到 {len(news_df)} 条新闻")
            else:
                print(f"    {src} 无新闻数据")

        except Exception as e:
            print(f"    获取 {src} 新闻时出错: {e}")
            continue

    if not all_news_data:
        print("未获取到任何 short news 数据")
        return None

    final_df = pd.concat(all_news_data, ignore_index=True)

    # 1. 标准化content列，处理换行符等
    print("正在标准化新闻内容...")
    final_df['content'] = final_df['content'].apply(normalize_content)
    final_df = final_df[final_df['content'] != ''] # Drop rows with empty content

    # 2. 基于content列去重
    print("正在进行内容去重...")
    original_count = len(final_df)
    final_df = final_df.drop_duplicates(subset=['content'], keep='first')
    dedup_count = original_count - len(final_df)
    if dedup_count > 0:
        print(f"去重完成，删除了 {dedup_count} 条内容重复的新闻。")
    else:
        print("内容去重完成，无重复内容。")

    final_df['datetime'] = pd.to_datetime(final_df['datetime'], format='mixed')
    final_df = final_df.sort_values('datetime')
    print(f"总共获取到 {len(final_df)} 条 short news")

    # 3. 创建输出目录和文件路径
    year_month = date[:6]
    output_dir = os.path.join(OUTPUT_DATA_DIR, year_month)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{date}_short_news.csv")

    final_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Short news 数据已保存到: {output_path}")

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
    print(f"正在获取 {date} 的 long news 数据...")

    all_news_data = []

    # 2. 获取long news数据（分12个2小时时间段）
    for hour in range(0, 24, 2):  # 0, 2, 4, ..., 22
        try:
            start_hour = f"{hour:02d}:00:00"
            if hour == 22:
                end_hour = "23:59:59"
            else:
                end_hour = f"{hour + 1:02d}:59:59"

            segment_start = date_obj.strftime(f'%Y-%m-%d {start_hour}')
            segment_end = date_obj.strftime(f'%Y-%m-%d {end_hour}')

            print(f"  获取时间段 {start_hour} - {end_hour} 的新闻...")

            major_news_df = pro.major_news(
                start_date=segment_start,
                end_date=segment_end,
                fields='src, pub_time, title, content'
            )

            if not major_news_df.empty:
                major_news_df = major_news_df.rename(columns={'pub_time': 'datetime'})
                major_news_df['content'] = major_news_df['content'].apply(clean_html_content)
                major_news_df = major_news_df[['src', 'datetime', 'title', 'content']]
                all_news_data.append(major_news_df)
                print(f"    获取到 {len(major_news_df)} 条新闻")
            else:
                print(f"    时间段 {start_hour}-{end_hour} 无新闻数据")

        except Exception as e:
            print(f"    获取时间段 {start_hour}-{end_hour} 新闻时出错: {e}")
            continue

    if not all_news_data:
        print("未获取到任何 long news 数据")
        return None

    final_df = pd.concat(all_news_data, ignore_index=True)

    # 1. 标准化content列，处理换行符等
    print("正在标准化新闻内容...")
    final_df['content'] = final_df['content'].apply(normalize_content)
    final_df = final_df[final_df['content'] != '']  # Drop rows with empty content

    # 2. 基于content列去重
    print("正在进行内容去重...")
    original_count = len(final_df)
    final_df = final_df.drop_duplicates(subset=['content'], keep='first')
    dedup_count = original_count - len(final_df)
    if dedup_count > 0:
        print(f"去重完成，删除了 {dedup_count} 条内容重复的新闻。")
    else:
        print("内容去重完成，无重复内容。")

    final_df['datetime'] = pd.to_datetime(final_df['datetime'], format='mixed')
    final_df = final_df.sort_values('datetime')
    print(f"总共获取到 {len(final_df)} 条 long news")

    # 3. 创建输出目录和文件路径
    year_month = date[:6]
    output_dir = os.path.join(OUTPUT_DATA_DIR, year_month)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{date}_long_news.csv")

    final_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"Long news 数据已保存到: {output_path}")

    return output_path

def test_1d_news(date):
    fetch_1d_short_news(date)
    fetch_1d_long_news(date)

if __name__ == "__main__":
    target_date = '20250702'
    test_1d_news(target_date)