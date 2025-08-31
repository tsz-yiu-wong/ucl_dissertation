import os
import glob
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
# import openai #不再需要
import sys
# from concurrent.futures import ThreadPoolExecutor, as_completed #不再需要

#
# ----------------- 配置 -----------------
#
# --- 路径配置 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(CURRENT_DIR, "..", "..", "..", "..")
sys.path.append(os.path.dirname(CURRENT_DIR)) # 保证可以导入上级目录的模块

# 数据集来自 format_dataset.py 的输出
DATA_DIR = os.path.join(PROJECT_DIR, "crypto", "news", "strategy1_vector", "dataset_practice")
DATASET = ["20250717.parquet"] # 使用构建好的数据集

# 模型文件所在的目录
MODEL_DIR = os.path.join(PROJECT_DIR, "crypto", "news", "strategy1_vector", "models", "20250725_181700")

# 计算投资组合价值所需的文件
# weekly_weights.csv 不再需要，因为我们只交易BTC
# WEIGHTS_PATH = os.path.join(PROJECT_DIR, "data", "influxdb", "weekly_weights.csv")
# main_coins_practice/ 包含了回测期间的币种价格
PRICE_DIR = os.path.join(PROJECT_DIR, "data", "influxdb", "main_coins_practice")

# 生成模型输入特征所需的价格数据 (与训练时保持一致)
# 我们假设模型是基于更广泛的市场数据训练的
FEATURE_PRICE_DIR = os.path.join(PROJECT_DIR, "data", "influxdb", "main_coins")

# 结果输出目录
RESULT_DIR = os.path.join(CURRENT_DIR, "result")
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_RESULT_DIR = os.path.join(RESULT_DIR, time_str)


# --- 回测参数 ---
INITIAL_CAPITAL = 1000000.0
TRADE_AMOUNT = 10000.0

# --- OpenAI 配置 (不再需要) ---
# try:
#     client = openai.OpenAI()
# except openai.APIKeyNotFoundError:
#     print("错误: OpenAI API 密钥未找到。请设置 OPENAI_API_KEY 环境变量。")
#     client = None

# # --- 并行处理配置 (不再需要) ---
# MAX_WORKERS = os.cpu_count() or 1

#
# ----------------- PyTorch 模型定义 (与训练脚本保持一致) -----------------
#

# --- 全局常量 ---
NUM_CATEGORIES = 11
CAT_EMBEDDING_DIM = 32
DROPOUT_RATE = 0.6 # 虽然在eval模式下不生效，但保持定义一致性

class MultiBranchMLP(nn.Module):
    def __init__(self, num_classes, text_embedding_dim=1536, num_categories=NUM_CATEGORIES, cat_embedding_dim=CAT_EMBEDDING_DIM, other_features_dim=5):
        super(MultiBranchMLP, self).__init__()
        
        # 1. Text Branch
        self.text_norm = nn.LayerNorm(text_embedding_dim)
        self.text_branch = nn.Sequential(
            nn.Linear(text_embedding_dim, 1024),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE)
        )

        # 2. Categorical Branch
        self.cat_branch = nn.Sequential(
            nn.Linear(num_categories, 64),
            nn.ReLU(),
            nn.Linear(64, cat_embedding_dim),
            nn.ReLU()
        )

        # 3. Other Features Branch
        self.other_branch = nn.Sequential(
            nn.Linear(other_features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 4. Classifier Head
        combined_dim = 512 + cat_embedding_dim + 32
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(128, num_classes)
        )

    def forward(self, x_text, x_cat, x_other):
        text_out = self.text_branch(self.text_norm(x_text))
        cat_out = self.cat_branch(x_cat)
        other_out = self.other_branch(x_other)
        combined = torch.cat([text_out, cat_out, other_out], dim=1)
        return self.classifier(combined)

#
# ----------------- 辅助函数 -----------------
#
# (get_embedding 不再需要)
# def get_embedding(text, model="text-embedding-3-small"):
#     """使用OpenAI API为给定文本生成嵌入向量。"""
#     if not client:
#         return None
#     try:
#         text = text.replace("\n", " ")
#         response = client.embeddings.create(input=[text], model=model)
#         return response.data[0].embedding
#     except Exception as e:
#         # print(f"获取嵌入时出错 for text: '{text[:50]}...': {e}")
#         return None

def load_model_and_preprocessors(model_dir):
    """加载模型、scaler、标签映射和阈值。"""
    print(f"从目录 {model_dir} 加载模型及预处理器...")
    
    # 查找文件，不依赖于固定的 RETURN_TIME
    model_path = glob.glob(os.path.join(model_dir, 'nn_model_sign_*.pth'))[0]
    scaler_path = glob.glob(os.path.join(model_dir, 'market_features_scaler_*.joblib'))[0]
    mapping_path = glob.glob(os.path.join(model_dir, 'nn_label_mapping_sign_*.json'))[0]
    threshold_path = os.path.join(model_dir, 'best_threshold.json')

    # 加载标签映射
    with open(mapping_path, 'r') as f:
        label_mapping = json.load(f)
    num_classes = len(label_mapping)

    # 初始化并加载模型
    model = MultiBranchMLP(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 加载scaler和阈值
    scaler = joblib.load(scaler_path)
    with open(threshold_path, 'r') as f:
        best_threshold = json.load(f)['best_threshold']
        
    print("模型及预处理器加载完成。")
    return model, scaler, label_mapping, best_threshold

# --- 价格计算函数 ---
price_data_cache = {}
feature_price_data_cache = {}

def load_price_data(symbols: list, price_dir: str, cache: dict) -> dict:
    """为给定的代币符号列表加载价格数据并缓存。"""
    for symbol in symbols:
        if symbol in cache:
            continue
        
        search_pattern = os.path.join(price_dir, f"{symbol.lower()}_*.csv")
        file_list = glob.glob(search_pattern)

        if not file_list:
            # print(f"警告: 在 {price_dir} 找不到代币 {symbol} 的价格文件。")
            continue
        
        try:
            df = pd.read_csv(file_list[0])
            df['time'] = pd.to_datetime(df['time'])
            df.set_index('time', inplace=True)
            df.sort_index(inplace=True)
            cache[symbol] = df
        except Exception as e:
            print(f"加载或处理文件 {file_list[0]} 时出错: {e}")
    return cache

# (get_weights_for_date 不再需要)
# def get_weights_for_date(target_date: datetime) -> pd.DataFrame:
#     """获取指定日期的最新投资组合权重。"""
#     weights_df = pd.read_csv(WEIGHTS_PATH)
#     weights_df['week_start'] = pd.to_datetime(weights_df['week_start'], format='%Y-%m-%d')
#     relevant_weights = weights_df[weights_df['week_start'] <= target_date]
#     if relevant_weights.empty:
#         return None
#     latest_week_start = relevant_weights['week_start'].max()
#     return relevant_weights[relevant_weights['week_start'] == latest_week_start]

def get_asset_price(target_time: datetime, symbol: str, prices_dfs: dict) -> float:
    """计算特定时间单个资产的价格。"""
    if symbol not in prices_dfs:
        return np.nan
    
    price_df = prices_dfs[symbol]
    try:
        price = price_df.asof(target_time)['price_usd']
        if pd.isna(price): return np.nan
        return price
    except (KeyError, TypeError):
        return np.nan

# --- 特征构建函数 ---
CATEGORIES_TYPE = ["COMMODITY", "FIAT", "MARKET", "REGULATION", "ASIA", "EXCHANGE", "TECHNOLOGY", "FORKS", "BLOCKCHAIN", "PEOPLE", "OTHER"]
CATEGORY_MAP = {cat: i for i, cat in enumerate(CATEGORIES_TYPE)}

def get_market_features(timestamp: datetime, btc_price_df: pd.DataFrame):
    """获取指定时间点的市场特征 (基于BTC)"""
    market_feature_cols = ['price_usd', 'percent_change_1h', 'percent_change_24h', 'percent_change_7d']
    if btc_price_df is None:
        return pd.Series([0] * len(market_feature_cols), index=market_feature_cols)
    try:
        features = btc_price_df.asof(timestamp)[market_feature_cols]
        return features.fillna(0)
    except (KeyError, TypeError):
        return pd.Series([0] * len(market_feature_cols), index=market_feature_cols)

def prepare_tensors_from_row(row, scaler, btc_price_df, device):
    """从DataFrame的单行中构建模型输入张量。"""
    # 1. 文本嵌入
    news_vector = row['news_vector']

    # 2. 类别特征
    multi_hot_categories = row['categories']

    # 3. 其他特征 (情绪 + 市场)
    sentiment_feature = {'positive': 1, 'negative': 0}.get(row.get('sentiment'), 0.5)

    # 从BTC价格数据中动态获取市场特征
    dt_object = row['time']
    market_features = get_market_features(dt_object, btc_price_df)
    
    # 标准化市场特征
    scaled_market_features = scaler.transform(market_features.values.reshape(1, -1))
    
    other_features = np.hstack([sentiment_feature, scaled_market_features.flatten()])

    # 4. 转换为PyTorch张量 (添加 .copy() 消除 UserWarning)
    x_text = torch.FloatTensor(np.array(news_vector).copy()).unsqueeze(0).to(device)
    x_cat = torch.FloatTensor(np.array(multi_hot_categories).copy()).unsqueeze(0).to(device)
    x_other = torch.FloatTensor(other_features.copy()).unsqueeze(0).to(device)

    return x_text, x_cat, x_other


def generate_report(trades_df, portfolio_history_df, trade_details, output_dir, initial_capital, final_cash, final_units, price_data_cache):
    """生成CSV报告、图表和性能指标文本文件。"""
    # 0. 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存交易日志
    csv_path = os.path.join(output_dir, 'backtest_trades.csv')
    trades_df.to_csv(csv_path, index=False)
    print(f"交易日志已保存到: {csv_path}")

    # --- 准备数据用于计算 ---
    portfolio_history_df['timestamp'] = pd.to_datetime(portfolio_history_df['timestamp'])
    portfolio_history_df = portfolio_history_df.sort_values('timestamp').set_index('timestamp')
    
    # --- 计算最终资产价值 ---
    final_value = portfolio_history_df['total_value'].iloc[-1]

    # --- 获取回测时段 ---
    start_date = portfolio_history_df.index[0]
    end_date = portfolio_history_df.index[-1]
    
    # --- 计算指标 ---
    # 1. Total Return
    total_return = (final_value - initial_capital) / initial_capital
    
    # 2. Annualized Return
    total_days = (portfolio_history_df.index[-1] - portfolio_history_df.index[0]).days
    annualized_return = (1 + total_return) ** (365.0 / total_days) - 1 if total_days > 0 else 0
    
    # 3. Sharpe Ratio
    daily_returns = portfolio_history_df['total_value'].pct_change().dropna()
    sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(365) if daily_returns.std() != 0 else 0
    
    # 4. Max Drawdown
    cumulative_max = portfolio_history_df['total_value'].cummax()
    drawdown = (portfolio_history_df['total_value'] - cumulative_max) / cumulative_max
    max_drawdown = drawdown.min()
    
    # 5. Win Rate, Avg Trade Profit, Num Trades from trade_details
    trade_details_df = pd.DataFrame(trade_details)
    num_trades = len(trade_details_df)
    if num_trades > 0:
        win_rate = (trade_details_df['pnl'] > 0).sum() / num_trades
        avg_trade_profit = trade_details_df['pnl'].mean()
    else:
        win_rate = 0
        avg_trade_profit = 0

    # --- 生成报告文本 ---
    report_content = f"""
Backtest Performance Report
---------------------------------
Data Period: {start_date.strftime('%Y-%m-%d %H:%M:%S')} to {end_date.strftime('%Y-%m-%d %H:%M:%S')}
Initial Capital: ${initial_capital:,.2f}
Final Portfolio Value: ${final_value:,.2f}

Key Performance Indicators:
---------------------------------
Total Return: {total_return:+.2%}
Annualized Return: {annualized_return:+.2%}
Sharpe Ratio: {sharpe_ratio:.2f}
Max Drawdown: {max_drawdown:-.2%}
Win Rate: {win_rate:.2%}
Avg Trade Profit: ${avg_trade_profit:,.2f}
Num Trades: {num_trades}

"""
    
    # 保存报告到txt文件
    report_path = os.path.join(output_dir, 'performance_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_content)
    print(f"回测表现报告已保存到: {report_path}")

    # 打印到控制台
    print("\n--- 回测表现摘要 ---")
    print(report_content)


    # --- 绘制图表 ---
    
    # 2. 绘制整体表现图表
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(16, 8))

    # 绘制资产组合价值曲线
    ax.plot(portfolio_history_df.index, portfolio_history_df['total_value'], label='Portfolio Value', color='royalblue', linewidth=2)
    
    # 标记买卖点
    buy_trades = trades_df[trades_df['signal'] == 1]
    sell_trades = trades_df[trades_df['signal'] == -1]
    
    ax.scatter(buy_trades['timestamp'], buy_trades['portfolio_value_at_trade'], label='Buy Signal', marker='^', color='limegreen', alpha=1, s=100, zorder=5)
    ax.scatter(sell_trades['timestamp'], sell_trades['portfolio_value_at_trade'], label='Sell Signal', marker='v', color='crimson', alpha=1, s=100, zorder=5)

    # 格式化图表
    ax.set_title('Backtest Results: Portfolio Value Over Time', fontsize=18)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()

    # 保存图表
    plot_path = os.path.join(output_dir, 'backtest_performance.png')
    plt.savefig(plot_path, dpi=300)
    print(f"回测表现图已保存到: {plot_path}")
    plt.close()

    # --- 3. 生成每日K线风格图 ---
    daily_plots_dir = os.path.join(output_dir, "daily_plots")
    os.makedirs(daily_plots_dir, exist_ok=True)
    print(f"正在生成每日表现图，将保存到: {daily_plots_dir}")
    
    # 在这里需要重置索引以进行日期分组
    portfolio_history_for_plot = portfolio_history_df.reset_index()
    portfolio_history_for_plot['date'] = portfolio_history_for_plot['timestamp'].dt.date
    if not trades_df.empty:
        trades_df['date'] = trades_df['timestamp'].dt.date

    all_dates = portfolio_history_for_plot['date'].unique()

    for date in tqdm(all_dates, desc="生成每日图表"):
        fig, ax = plt.subplots(figsize=(16, 8))

        daily_portfolio_data = portfolio_history_for_plot[portfolio_history_for_plot['date'] == date]
        ax.plot(daily_portfolio_data['timestamp'], daily_portfolio_data['total_value'], label='Portfolio Value', color='royalblue', linewidth=2)

        if not trades_df.empty:
            daily_trades = trades_df[trades_df['date'] == date]
            buy_trades = daily_trades[daily_trades['signal'] == 1]
            sell_trades = daily_trades[daily_trades['signal'] == -1]
            
            if not buy_trades.empty:
                ax.scatter(buy_trades['timestamp'], buy_trades['portfolio_value_at_trade'], label='Buy', marker='^', color='limegreen', s=120, zorder=5)
            if not sell_trades.empty:
                ax.scatter(sell_trades['timestamp'], sell_trades['portfolio_value_at_trade'], label='Sell (8h later)', marker='v', color='crimson', s=120, zorder=5)

        # 格式化
        ax.set_title(f'Daily Portfolio Value: {date.strftime("%Y-%m-%d")}', fontsize=18)
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        
        # 使用时间格式化x轴
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.xticks(rotation=45)
        plt.tight_layout()

        daily_plot_path = os.path.join(daily_plots_dir, f'performance_{date.strftime("%Y-%m-%d")}.png')
        plt.savefig(daily_plot_path, dpi=150)
        plt.close(fig)

    # --- 4. 计算并保存每日盈亏 ---
    print("\n--- 每日盈亏分析 ---")
    daily_df = portfolio_history_df.copy()
    # daily_df.set_index('timestamp', inplace=True) # 索引已在前面设置
    
    daily_values = daily_df['total_value'].resample('D').last().ffill()
    daily_pnl = daily_values.diff().dropna()
    
    if not daily_pnl.empty:
        profit_days = (daily_pnl > 0).sum()
        loss_days = (daily_pnl < 0).sum()
        total_days_pnl = len(daily_pnl)
        win_rate_days = profit_days / total_days_pnl if total_days_pnl > 0 else 0
        avg_profit = daily_pnl[daily_pnl > 0].mean()
        avg_loss = daily_pnl[daily_pnl < 0].mean()
        
        print(f"总分析天数: {total_days_pnl}")
        print(f"盈利天数: {profit_days}")
        print(f"亏损天数: {loss_days}")
        print(f"胜率 (按天): {win_rate_days:.2%}")
        if not pd.isna(avg_profit): print(f"平均每日盈利: ${avg_profit:,.2f}")
        if not pd.isna(avg_loss): print(f"平均每日亏损: ${avg_loss:,.2f}")

        daily_pnl_df = daily_pnl.reset_index()
        daily_pnl_df.columns = ['date', 'pnl']
        daily_pnl_csv_path = os.path.join(output_dir, 'daily_pnl.csv')
        daily_pnl_df.to_csv(daily_pnl_csv_path, index=False)
        print(f"每日盈亏数据已保存到: {daily_pnl_csv_path}")

        plt.figure(figsize=(16, 8))
        daily_pnl_df['color'] = ['g' if x >= 0 else 'r' for x in daily_pnl_df['pnl']]
        plt.bar(daily_pnl_df['date'], daily_pnl_df['pnl'], color=daily_pnl_df['color'], width=0.8)
        plt.title('Daily Profit and Loss', fontsize=18)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Daily PnL ($)', fontsize=12)
        plt.grid(axis='y', linestyle='--', linewidth=0.5)
        plt.tight_layout()
        
        daily_pnl_plot_path = os.path.join(output_dir, 'daily_pnl.png')
        plt.savefig(daily_pnl_plot_path, dpi=300)
        plt.close()
        print(f"每日盈亏图已保存到: {daily_pnl_plot_path}")
    else:
        print("没有足够的数据来计算每日盈亏。")


# (process_news_file 不再需要)
# def process_news_file(file_path):
#     """加载单个json文件并返回其中的新闻列表"""
#     try:
#         with open(file_path, 'r', encoding='utf-8') as f:
#             data = json.load(f)
#         if isinstance(data, dict):
#             return data.get('Data', [])
#         elif isinstance(data, list):
#             return data
#     except Exception:
#         return []
#     return []

#
# ----------------- 主执行逻辑 -----------------
#

if __name__ == '__main__':
    # 0. 初始化
    print("--- 开始实测/回测流程 ---")
    os.makedirs(RUN_RESULT_DIR, exist_ok=True)
    
    # 1. 设备配置 (自动选择MPS, CUDA或CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("检测到 MPS (Apple Silicon GPU)，将使用其进行推理。")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("检测到 CUDA GPU，将使用其进行推理。")
    else:
        device = torch.device("cpu")
        print("未检测到可用GPU，将使用CPU进行推理。")

    # (OpenAI client check 不再需要)
    # if not client:
    #     print("OpenAI client 未初始化，无法获取新闻嵌入，程序退出。")
    #     sys.exit(1)

    # 2. 加载模型和预处理器
    model, scaler, label_mapping, best_threshold = load_model_and_preprocessors(MODEL_DIR)
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    
    # 3. 加载并合并所有数据集
    print(f"从 {DATA_DIR} 加载数据集...")
    parquet_files = [os.path.join(DATA_DIR, f) for f in DATASET]
    
    df_list = [pd.read_parquet(file) for file in parquet_files]
    full_df = pd.concat(df_list, ignore_index=True)
    full_df['time'] = pd.to_datetime(full_df['time'])
    full_df = full_df.sort_values('time').reset_index(drop=True)
    print(f"数据集加载并排序完成，共 {len(full_df)} 条记录。")


    # 4. 预加载价格数据以提高效率
    print("预加载所有需要的价格数据...")
    # 只交易BTC
    trading_symbols = ['BTC']
    # 为特征工程加载BTC数据
    feature_symbols = ['BTC']
    
    load_price_data(trading_symbols, PRICE_DIR, price_data_cache)
    load_price_data(feature_symbols, FEATURE_PRICE_DIR, feature_price_data_cache)
    
    # 用于交易的价格数据
    trading_btc_price_df = price_data_cache.get('BTC')
    # 用于特征工程的价格数据
    feature_btc_price_df = feature_price_data_cache.get('BTC')
    print("价格数据预加载完成。")

    # 5. 初始化回测账户
    cash = INITIAL_CAPITAL
    position_units = 0.0 # 持有的BTC数量
    total_value = INITIAL_CAPITAL
    
    trades = []
    # 从数据集的第一条记录时间开始
    start_time = full_df['time'].iloc[0]
    portfolio_history = [{'timestamp': start_time, 'total_value': INITIAL_CAPITAL}]
    trade_details = [] # 存储每笔完整交易(开仓+平仓)的详细信息
    
    # 待处理的计划平仓任务
    scheduled_closes = []

    # 6. 开始回测循环
    print("\n--- 开始回测循环 ---")
    # (不再需要权重逻辑)
    # current_weights = None
    # last_weight_check_date = None

    for index, row in tqdm(full_df.iterrows(), total=len(full_df), desc="处理新闻并模拟交易"):
        dt_object = row['time'] # 新闻时间

        # (不再需要权重检查)
        # if last_weight_check_date is None or dt_object.date() > last_weight_check_date:
        #     ...
        # if current_weights is None:
        #     continue
            
        # 在处理新信号前，先处理到期的平仓任务
        # ------------------------------------------------------------------
        # 使用当前新闻时间作为检查时间点
        current_btc_price = get_asset_price(dt_object, 'BTC', price_data_cache)
        
        if not pd.isna(current_btc_price) and current_btc_price > 0:
            closes_to_process_now = [c for c in scheduled_closes if dt_object >= c['exec_time']]
            if closes_to_process_now:
                closes_to_process_now.sort(key=lambda x: x['exec_time'])
                
                for task in closes_to_process_now:
                    # 获取任务执行时间的准确价格
                    price_at_exec_time = get_asset_price(task['exec_time'], 'BTC', price_data_cache)
                    if pd.isna(price_at_exec_time) or price_at_exec_time <= 0: continue

                    signal = 0
                    trade_amount = 0
                    executed = False

                    if task['type'] == 'close_long': # 平多仓
                        if position_units > 0:
                            units_to_sell = min(task['units'], position_units)
                            position_units -= units_to_sell
                            cash += units_to_sell * price_at_exec_time
                            signal = -1 # 表示卖出平仓
                            trade_amount = -units_to_sell * price_at_exec_time
                            
                            trade_pnl = (price_at_exec_time - task['entry_price']) * units_to_sell
                            trade_details.append({
                                'entry_time': task['entry_time'], 'exit_time': task['exec_time'],
                                'pnl': trade_pnl
                            })
                            executed = True
                    
                    elif task['type'] == 'close_short': # 平空仓
                        units_to_buy = task['units']
                        if cash >= units_to_buy * price_at_exec_time:
                             position_units += units_to_buy
                             cash -= units_to_buy * price_at_exec_time
                             signal = 1 # 表示买入平仓
                             trade_amount = units_to_buy * price_at_exec_time

                             trade_pnl = (task['entry_price'] - price_at_exec_time) * units_to_buy
                             trade_details.append({
                                 'entry_time': task['entry_time'], 'exit_time': task['exec_time'],
                                 'pnl': trade_pnl
                             })
                             executed = True

                    if executed:
                        current_value_at_trade = cash + position_units * price_at_exec_time
                        profit = current_value_at_trade - INITIAL_CAPITAL
                        trades.append({
                            'timestamp': task['exec_time'], 'signal': signal, 'price': price_at_exec_time,
                            'trade_amount_usd': trade_amount, 'position_units': position_units,
                            'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
                        })
                        portfolio_history.append({'timestamp': task['exec_time'], 'total_value': current_value_at_trade})

                # 移除已处理的任务
                scheduled_closes = [c for c in scheduled_closes if dt_object < c['exec_time']]
        # ------------------------------------------------------------------

        # 准备模型输入
        tensors = prepare_tensors_from_row(row, scaler, feature_btc_price_df, device)
        if tensors is None: continue
        x_text, x_cat, x_other = tensors
        
        # 模型预测
        with torch.no_grad():
            outputs = model(x_text, x_cat, x_other)
            probs = torch.softmax(outputs, dim=1)
            
            # 获取 "买入" 信号的概率
            prob_for_buy = probs[0, label_mapping.get(1, -1)]
            
            # 获取原始预测标签 (-1 或 1)
            _, predicted_idx = torch.max(outputs.data, 1)
            predicted_label = reverse_label_mapping.get(predicted_idx.item())

        # 信号生成: 优先处理高置信度买入，否则检查卖出信号
        signal = 0
        if prob_for_buy >= best_threshold:
            signal = 1
        elif predicted_label == -1:
            signal = -1
        
        if signal == 0:
            # 即使没有交易，也记录一下此刻的资产价值，使曲线更平滑
            price_at_time = get_asset_price(dt_object, 'BTC', price_data_cache)
            if not pd.isna(price_at_time):
                 portfolio_history.append({'timestamp': dt_object, 'total_value': cash + position_units * price_at_time})
            continue

        # 根据新闻时间计算交易时间
        if dt_object.second < 30:
            trade_time = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=1)
        else:
            trade_time = dt_object.replace(second=0, microsecond=0) + timedelta(minutes=2)

        # 获取交易时间的价格并执行开仓交易
        price_at_trade_time = get_asset_price(trade_time, 'BTC', price_data_cache)
        
        if pd.isna(price_at_trade_time) or price_at_trade_time <= 0:
            continue

        trade_executed = False
        # --- 开多仓 ---
        if signal == 1:
            if cash >= TRADE_AMOUNT:
                units_to_buy = TRADE_AMOUNT / price_at_trade_time
                position_units += units_to_buy
                cash -= TRADE_AMOUNT
                # 计划8小时后卖出对应'单元'
                scheduled_closes.append({'exec_time': trade_time + pd.Timedelta(hours=8), 'units': units_to_buy, 'type': 'close_long', 'entry_price': price_at_trade_time, 'entry_time': trade_time})
                trade_executed = True
        
        # --- 开空仓 ---
        elif signal == -1:
            # 假设允许无保证金做空
            units_to_sell = TRADE_AMOUNT / price_at_trade_time
            position_units -= units_to_sell
            cash += TRADE_AMOUNT # 做空时现金增加
            # 计划8小时后买入对应'单元'
            scheduled_closes.append({'exec_time': trade_time + pd.Timedelta(hours=8), 'units': units_to_sell, 'type': 'close_short', 'entry_price': price_at_trade_time, 'entry_time': trade_time})
            trade_executed = True

        # 如果执行了交易，则记录
        if trade_executed:
            current_value_at_trade = cash + position_units * price_at_trade_time
            profit = current_value_at_trade - INITIAL_CAPITAL
            trades.append({
                'timestamp': trade_time, 'signal': signal, 'price': price_at_trade_time,
                'trade_amount_usd': TRADE_AMOUNT if signal == 1 else -TRADE_AMOUNT,
                'position_units': position_units,
                'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
            })
            portfolio_history.append({'timestamp': trade_time, 'total_value': current_value_at_trade})
    
    print("\n--- 回测结束 ---")
    
    # 在结束时，处理所有剩余的计划任务 (如果有)
    if scheduled_closes:
        print("处理回测期结束后剩余的平仓任务...")
        # 按执行时间排序
        scheduled_closes.sort(key=lambda x: x['exec_time'])
        
        for task in scheduled_closes:
            final_timestamp = task['exec_time']
            final_price = get_asset_price(final_timestamp, 'BTC', price_data_cache)
            if pd.isna(final_price): continue

            signal = 0
            trade_amount = 0
            executed = False

            if task['type'] == 'close_long' and position_units > 0:
                units_to_sell = min(task['units'], position_units)
                position_units -= units_to_sell
                cash += units_to_sell * final_price
                signal = -1 # 表示卖出平仓
                trade_amount = -units_to_sell * final_price

                trade_pnl = (final_price - task['entry_price']) * units_to_sell
                trade_details.append({
                    'entry_time': task['entry_time'], 'exit_time': final_timestamp,
                    'pnl': trade_pnl
                })
                executed = True
            
            elif task['type'] == 'close_short' and position_units < 0:
                 units_to_buy = task['units']
                 if cash >= units_to_buy * final_price:
                     position_units += units_to_buy
                     cash -= units_to_buy * final_price
                     signal = 1 # 表示买入平仓
                     trade_amount = units_to_buy * final_price

                     trade_pnl = (task['entry_price'] - final_price) * units_to_buy
                     trade_details.append({
                         'entry_time': task['entry_time'], 'exit_time': final_timestamp,
                         'pnl': trade_pnl
                     })
                     executed = True

            if executed:
                current_value_at_trade = cash + position_units * final_price
                profit = current_value_at_trade - INITIAL_CAPITAL
                trades.append({
                    'timestamp': final_timestamp, 'signal': signal, 'price': final_price,
                    'trade_amount_usd': trade_amount, 'position_units': position_units,
                    'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
                })
                portfolio_history.append({'timestamp': final_timestamp, 'total_value': current_value_at_trade})
    
    # 7. 生成报告
    if not trades:
        print("回测期间没有发生任何交易。")
    else:
        trades_df = pd.DataFrame(trades)
        portfolio_history_df = pd.DataFrame(pd.DataFrame(portfolio_history).sort_values('timestamp').drop_duplicates('timestamp'))
        
        generate_report(
            trades_df, 
            portfolio_history_df, 
            trade_details,
            RUN_RESULT_DIR,
            INITIAL_CAPITAL,
            cash,
            position_units,
            price_data_cache
        )

    print("\n--- 流程执行完毕。---")


