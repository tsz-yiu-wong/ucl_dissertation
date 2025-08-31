import pandas as pd
import os
from datetime import datetime, timedelta
import numpy as np
import glob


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

WEEKLY_WEIGHTS_PATH = os.path.join(PROJECT_ROOT, 'data/influxdb/weekly_weights.csv')
PRICE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data/influxdb/main_coins')


def get_weights_for_date(target_date: datetime) -> pd.DataFrame:
    """
    根据目标日期从 weekly_weights.csv 文件中获取最新的投资组合权重。

    Args:
        target_date: 需要查询权重的日期。

    Returns:
        一个DataFrame，包含适用于目标日期的各资产权重。
    """
    try:
        weights_df = pd.read_csv(WEEKLY_WEIGHTS_PATH)
        weights_df['week_start'] = pd.to_datetime(weights_df['week_start'], format='%Y-%m-%d')
    except FileNotFoundError:
        print(f"错误: 权重文件未找到于 {WEEKLY_WEIGHTS_PATH}")
        return None

    # 筛选出所有小于等于目标日期的周权重
    relevant_weights = weights_df[weights_df['week_start'] <= target_date]
    if relevant_weights.empty:
        print(f"错误: 找不到适用于日期 {target_date.strftime('%Y-%m-%d')} 的权重数据。")
        return None

    # 找到最新的一个周作为当周的权重
    latest_week_start = relevant_weights['week_start'].max()
    return relevant_weights[relevant_weights['week_start'] == latest_week_start]


def load_price_data(symbols: list) -> dict:
    """
    为给定的代币符号列表加载价格数据。

    Args:
        symbols: 代币符号的列表 (例如 ['BTC', 'ETH']).

    Returns:
        一个字典，键是代币符号，值是对应的价格DataFrame。
    """
    prices_dfs = {}
    for symbol in symbols:
        # 文件名可能是小写, e.g., 'btc_...csv'
        search_pattern = os.path.join(PRICE_DATA_DIR, f"{symbol.lower()}_*.csv")
        file_list = glob.glob(search_pattern)

        if not file_list:
            print(f"警告: 找不到代币 {symbol} 的价格文件，将跳过。")
            continue

        # 假设每个代币只有一个价格文件
        price_file = file_list[0]
        try:
            df = pd.read_csv(price_file)
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
            df.sort_index(inplace=True)
            prices_dfs[symbol] = df
        except Exception as e:
            print(f"加载或处理文件 {price_file} 时出错: {e}")

    return prices_dfs


def get_portfolio_price(target_time: datetime, weights_df: pd.DataFrame, prices_dfs: dict) -> float:
    """
    计算在特定时间的投资组合总价格。

    Args:
        target_time: 目标时间。
        weights_df: 投资组合权重。
        prices_dfs: 包含价格数据的字典。

    Returns:
        投资组合的总价格。如果任何资产价格缺失，则返回 np.nan。
    """
    portfolio_price = 0.0
    for _, row in weights_df.iterrows():
        symbol = row['symbol']
        weight = row['capped_and_normalized_weight']

        if symbol not in prices_dfs:
            continue  # 如果价格数据未加载，则跳过

        price_df = prices_dfs[symbol]
        try:
            # 使用 asof 获取在目标时间或之前最近的价格
            price = price_df.asof(target_time)['price_usd']
            if pd.isna(price):
                # print(f"警告: 在 {target_time} 未找到代币 {symbol} 的价格。")
                return np.nan
            portfolio_price += weight * price
        except (KeyError, TypeError):
            # 如果 asof 返回 None (因为 target_time 在所有数据点之前)
            # print(f"警告: 在 {target_time} 未找到代币 {symbol} 的价格。")
            return np.nan

    return portfolio_price if portfolio_price > 0 else np.nan


def calculate_portfolio_metrics(time_str: str):
    """
    计算并打印所有指定的投资组合指标。

    Args:
        time_str: "yyyy-mm-dd HH:MM" 格式的输入时间字符串。
    """
    try:
        t = datetime.strptime(time_str, "%Y-%m-%d %H:%M")
    except ValueError:
        print("错误: 日期格式无效。请使用 'yyyy-mm-dd HH:MM' 格式。")
        return

    #print(f"开始为基准时间 t = {t.strftime('%Y-%m-%d %H:%M')} 计算指标...")

    # 1. 获取权重
    weights = get_weights_for_date(t)
    if weights is None or weights.empty:
        return
    symbols = weights['symbol'].tolist()
    #print(f"\n成功加载 {weights['week_start'].iloc[0].strftime('%Y-%m-%d')} 的权重，共 {len(symbols)} 个代币。")

    # 2. 加载价格数据
    prices = load_price_data(symbols)
    if not prices:
        print("错误: 未能加载任何价格数据，计算中止。")
        return
    #print(f"成功加载 {len(prices)} 个代币的价格数据。")


    # 3. 计算 P(t), P(t+1h), P(t+8h)
    t_plus_1h = t + timedelta(hours=1)
    t_plus_8h = t + timedelta(hours=8)

    p_t = get_portfolio_price(t, weights, prices)
    p_t_1h = get_portfolio_price(t_plus_1h, weights, prices)
    p_t_8h = get_portfolio_price(t_plus_8h, weights, prices)
    
    #print("\n--- 价格与即时收益 ---")
    if any(pd.isna(p) for p in [p_t, p_t_1h, p_t_8h]):
        print("错误: 无法计算一个或多个时间点的价格，无法继续计算收益和Z-score。")
        print(f"P(t)       = {p_t}")
        print(f"P(t+1h)    = {p_t_1h}")
        print(f"P(t+8h)    = {p_t_8h}")
        return

    #print(f"P(t)       = {p_t:.6f}")
    #print(f"P(t+1h)    = {p_t_1h:.6f}")
    #print(f"P(t+8h)    = {p_t_8h:.6f}")

    # 4. 计算 r_t,1h 和 r_t,8h (使用百分比收益)
    r_t_1h = (p_t_1h / p_t) - 1
    r_t_8h = (p_t_8h / p_t) - 1

    #print(f"r_(t,1h)   = {r_t_1h:+.4%}")
    #print(f"r_(t,8h)   = {r_t_8h:+.4%}")

    # 5. 计算滚动指标
    #print("\n--- 滚动指标 (过去7天) ---")
    start_rolling_window = t - timedelta(days=7)
    
    # 我们以小时为单位生成价格序列来计算两种收益
    time_series_hourly = pd.date_range(start=start_rolling_window, end=t, freq='h')
    
    # 计算每个小时的投资组合价格
    portfolio_prices_hourly = [get_portfolio_price(ts, weights, prices) for ts in time_series_hourly]
    price_series = pd.Series(data=portfolio_prices_hourly, index=time_series_hourly).dropna()

    if len(price_series) < 10: # 需要足够数据点来计算
        print("错误: 过去7天内有效数据点不足，无法计算滚动指标。")
        return

    # 计算1小时收益序列
    returns_1h = price_series.pct_change(periods=1).dropna()
    # 计算8小时收益序列
    returns_8h = price_series.pct_change(periods=8).dropna()

    mu_1h = returns_1h.mean()
    sigma_1h = returns_1h.std()

    mu_8h = returns_8h.mean()
    sigma_8h = returns_8h.std()
    
    #print(f"滚动 μ_(1h)  = {mu_1h:+.4%}")
    #print(f"滚动 σ_(1h)  = {sigma_1h:.4%}")
    #print(f"滚动 μ_(8h)  = {mu_8h:+.4%}")
    #print(f"滚动 σ_(8h)  = {sigma_8h:.4%}")

    # 6. 计算 z-score
    #print("\n--- Z-Scores ---")
    if sigma_1h == 0 or sigma_8h == 0:
        print("错误：波动率为零，无法计算Z-score。")
        return
        
    z_t_1h = (r_t_1h - mu_1h) / sigma_1h
    z_t_8h = (r_t_8h - mu_8h) / sigma_8h
    
    #print(f"z_(t,1h)   = {z_t_1h:.4f}")
    #print(f"z_(t,8h)   = {z_t_8h:.4f}")
    #print("\n计算完成。")

    return z_t_1h, z_t_8h


if __name__ == '__main__':
    # --- 使用示例 ---
    # 请在此处更改为您想要计算的日期和时间
    # 格式为 "年-月-日 时:分"
    input_datetime_str = "2025-07-17 04:30"
    
    z_t_1h, z_t_8h = calculate_portfolio_metrics(input_datetime_str)
    print(f"z_t_1h = {z_t_1h:.4f}")
    print(f"z_t_8h = {z_t_8h:.4f}")
