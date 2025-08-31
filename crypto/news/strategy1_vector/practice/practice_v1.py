import os
import glob
import json
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
from tqdm import tqdm
from datetime import datetime
import matplotlib.pyplot as plt
import openai
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

#
# ----------------- 配置 -----------------
#
# --- 路径配置 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(CURRENT_DIR, "..", "..", "..", "..")
sys.path.append(os.path.dirname(CURRENT_DIR)) # 保证可以导入上级目录的模块

# 实测使用的新闻数据
NEWS_DIR = os.path.join(PROJECT_DIR, "data", "coindest", "news", "20250717")

# 模型文件所在的目录
MODEL_DIR = os.path.join(PROJECT_DIR, "crypto", "news", "strategy1_vector", "models", "20250724_124811")
DATA_DIR = os.path.join(PROJECT_DIR, "crypto", "news", "strategy1_vector", "dataset")
DATASET = ["20250713.parquet", "20250717.parquet"]
# 计算投资组合价值所需的文件
# weekly_weights.csv 定义了每周的持仓币种和权重
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "data", "influxdb", "weekly_weights.csv")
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
INITIAL_CAPITAL = 10000.0
TRADE_AMOUNT = 100.0

# --- OpenAI 配置 ---
try:
    client = openai.OpenAI()
except openai.APIKeyNotFoundError:
    print("错误: OpenAI API 密钥未找到。请设置 OPENAI_API_KEY 环境变量。")
    client = None

# --- 并行处理配置 ---
MAX_WORKERS = os.cpu_count() or 1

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

def get_embedding(text, model="text-embedding-3-small"):
    """使用OpenAI API为给定文本生成嵌入向量。"""
    if not client:
        return None
    try:
        text = text.replace("\n", " ")
        response = client.embeddings.create(input=[text], model=model)
        return response.data[0].embedding
    except Exception as e:
        # print(f"获取嵌入时出错 for text: '{text[:50]}...': {e}")
        return None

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

# --- 投资组合价格计算函数 (源自 cal_return.py) ---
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

def get_weights_for_date(target_date: datetime) -> pd.DataFrame:
    """获取指定日期的最新投资组合权重。"""
    weights_df = pd.read_csv(WEIGHTS_PATH)
    weights_df['week_start'] = pd.to_datetime(weights_df['week_start'], format='%Y-%m-%d')
    relevant_weights = weights_df[weights_df['week_start'] <= target_date]
    if relevant_weights.empty:
        return None
    latest_week_start = relevant_weights['week_start'].max()
    return relevant_weights[relevant_weights['week_start'] == latest_week_start]

def get_portfolio_price(target_time: datetime, weights_df: pd.DataFrame, prices_dfs: dict) -> float:
    """计算特定时间的投资组合总价格。"""
    portfolio_price = 0.0
    for _, row in weights_df.iterrows():
        symbol = row['symbol']
        weight = row['capped_and_normalized_weight']
        if symbol not in prices_dfs:
            continue
        
        price_df = prices_dfs[symbol]
        try:
            price = price_df.asof(target_time)['price_usd']
            if pd.isna(price): return np.nan
            portfolio_price += weight * price
        except (KeyError, TypeError):
            return np.nan
    return portfolio_price if portfolio_price > 0 else np.nan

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

def prepare_input_tensors(news_item: dict, scaler: joblib.Parallel, btc_price_df: pd.DataFrame):
    """从单个新闻条目构建模型输入张量。"""
    # 1. 文本嵌入
    news_text = news_item.get('BODY', '')
    if not news_text: return None
    news_vector = get_embedding(news_text)
    if news_vector is None: return None

    # 2. 类别特征
    multi_hot_categories = [0] * len(CATEGORIES_TYPE)
    for cat_data in news_item.get('CATEGORY_DATA', []):
        if cat_data.get('CATEGORY') in CATEGORY_MAP:
            multi_hot_categories[CATEGORY_MAP[cat_data['CATEGORY']]] = 1

    # 3. 其他特征 (情绪 + 市场)
    sentiment = news_item.get('SENTIMENT')
    sentiment_feature = {'positive': 1, 'negative': 0}.get(sentiment, 0.5) # 默认中性

    dt_object = datetime.fromtimestamp(news_item['PUBLISHED_ON'])
    market_features = get_market_features(dt_object, btc_price_df)
    
    # 标准化市场特征
    scaled_market_features = scaler.transform(market_features.values.reshape(1, -1))
    
    other_features = np.hstack([sentiment_feature, scaled_market_features.flatten()])

    # 4. 转换为PyTorch张量
    x_text = torch.FloatTensor(news_vector).unsqueeze(0).to(device)
    x_cat = torch.FloatTensor(multi_hot_categories).unsqueeze(0).to(device)
    x_other = torch.FloatTensor(other_features).unsqueeze(0).to(device)

    return x_text, x_cat, x_other


def generate_report(trades_df, portfolio_history_df, output_dir):
    """生成CSV报告和图表。"""
    # 0. 确保输出目录存在 (修复OSError)
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 保存CSV
    csv_path = os.path.join(output_dir, 'backtest_trades.csv')
    trades_df.to_csv(csv_path, index=False)
    print(f"交易日志已保存到: {csv_path}")

    # 2. 绘制图表
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(16, 8))

    # 绘制资产组合价值曲线
    ax.plot(portfolio_history_df['timestamp'], portfolio_history_df['total_value'], label='Portfolio Value', color='royalblue', linewidth=2)
    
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

    # --- 3. 生成每日图表 ---
    daily_plots_dir = os.path.join(output_dir, "daily_plots")
    os.makedirs(daily_plots_dir, exist_ok=True)
    print(f"正在生成每日表现图，将保存到: {daily_plots_dir}")

    portfolio_history_df['date'] = portfolio_history_df['timestamp'].dt.date
    if not trades_df.empty:
        trades_df['date'] = trades_df['timestamp'].dt.date

    all_dates = portfolio_history_df['date'].unique()

    for date in tqdm(all_dates, desc="生成每日图表"):
        fig, ax = plt.subplots(figsize=(16, 8))

        daily_portfolio_data = portfolio_history_df[portfolio_history_df['date'] == date]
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


def process_news_file(file_path):
    """加载单个json文件并返回其中的新闻列表"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data.get('Data', [])
        elif isinstance(data, list):
            return data
    except Exception:
        return []
    return []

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

    if not client:
        print("OpenAI client 未初始化，无法获取新闻嵌入，程序退出。")
        sys.exit(1)

    # 2. 加载模型和预处理器
    model, scaler, label_mapping, best_threshold = load_model_and_preprocessors(MODEL_DIR)
    reverse_label_mapping = {v: k for k, v in label_mapping.items()}
    
    # 3. 加载并排序所有新闻数据
    print(f"从 {NEWS_DIR} 加载新闻文件...")
    news_files = glob.glob(os.path.join(NEWS_DIR, "*.json"))
    
    all_news_items = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_file = {executor.submit(process_news_file, file_path): file_path for file_path in news_files}
        for future in tqdm(as_completed(future_to_file), total=len(news_files), desc="加载JSON文件"):
            all_news_items.extend(future.result())

    all_news_items.sort(key=lambda x: x.get('PUBLISHED_ON', float('inf')))
    print(f"新闻数据加载并排序完成，共 {len(all_news_items)} 条。")

    # 4. 预加载价格数据以提高效率
    print("预加载所有需要的价格数据...")
    # 获取所有可能用到的symbols
    all_weights_df = pd.read_csv(WEIGHTS_PATH)
    all_symbols = all_weights_df['symbol'].unique().tolist()
    # 为特征工程加载BTC数据
    feature_symbols = ['BTC']
    
    load_price_data(all_symbols, PRICE_DIR, price_data_cache)
    load_price_data(feature_symbols, FEATURE_PRICE_DIR, feature_price_data_cache)
    btc_price_df = feature_price_data_cache.get('BTC')
    print("价格数据预加载完成。")

    # 5. 初始化回测账户
    cash = INITIAL_CAPITAL
    position_units = 0.0 # 持有的投资组合份额
    total_value = INITIAL_CAPITAL
    
    trades = []
    portfolio_history = [{'timestamp': datetime.fromtimestamp(all_news_items[0]['PUBLISHED_ON']), 'total_value': INITIAL_CAPITAL}]
    
    # 待处理的计划卖出任务 (用于平多仓)
    scheduled_sells = []
    # 待处理的计划买入任务 (用于平空仓)
    scheduled_buys = []

    # 6. 开始回测循环
    print("\n--- 开始回测循环 ---")
    current_weights = None
    last_weight_check_date = None

    for news_item in tqdm(all_news_items, desc="处理新闻并模拟交易"):
        timestamp = news_item.get('PUBLISHED_ON')
        if not timestamp: continue
        
        dt_object = datetime.fromtimestamp(timestamp)

        # 检查是否需要更新权重 (每日检查一次)
        if last_weight_check_date is None or dt_object.date() > last_weight_check_date:
            weights_for_date = get_weights_for_date(dt_object)
            if weights_for_date is not None:
                current_weights = weights_for_date
            last_weight_check_date = dt_object.date()

        if current_weights is None:
            continue
            
        # 在处理新信号前，先处理到期的平仓任务
        # ------------------------------------------------------------------
        current_price_for_closing = get_portfolio_price(dt_object, current_weights, price_data_cache)
        
        if not pd.isna(current_price_for_closing) and current_price_for_closing > 0:
            # (A) 处理到期的卖出任务 (平多仓)
            if scheduled_sells:
                scheduled_sells.sort()
                sells_to_process_now = [s for s in scheduled_sells if dt_object >= s[0]]
                if sells_to_process_now:
                    for sell_time, sell_amount in sells_to_process_now:
                        if position_units <= 0: continue
                        units_to_sell = min(sell_amount / current_price_for_closing, position_units)
                        position_units -= units_to_sell
                        cash += units_to_sell * current_price_for_closing
                        
                        current_value_at_trade = cash + position_units * current_price_for_closing
                        profit = current_value_at_trade - INITIAL_CAPITAL
                        trades.append({
                            'timestamp': dt_object, 'signal': -1, 'price': current_price_for_closing,
                            'trade_amount_usd': -sell_amount, 'position_units': position_units,
                            'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
                        })
                        portfolio_history.append({'timestamp': dt_object, 'total_value': current_value_at_trade})
                    scheduled_sells = [s for s in scheduled_sells if dt_object < s[0]]

            # (B) 处理到期的买入任务 (平空仓)
            if scheduled_buys:
                scheduled_buys.sort()
                buys_to_process_now = [b for b in scheduled_buys if dt_object >= b[0]]
                if buys_to_process_now:
                    for buy_time, buy_amount in buys_to_process_now:
                        if cash < buy_amount: continue
                        units_to_buy = buy_amount / current_price_for_closing
                        position_units += units_to_buy
                        cash -= buy_amount

                        current_value_at_trade = cash + position_units * current_price_for_closing
                        profit = current_value_at_trade - INITIAL_CAPITAL
                        trades.append({
                            'timestamp': dt_object, 'signal': 1, 'price': current_price_for_closing,
                            'trade_amount_usd': buy_amount, 'position_units': position_units,
                            'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
                        })
                        portfolio_history.append({'timestamp': dt_object, 'total_value': current_value_at_trade})
                    scheduled_buys = [b for b in scheduled_buys if dt_object < b[0]]
        # ------------------------------------------------------------------

        # 准备模型输入
        tensors = prepare_input_tensors(news_item, scaler, btc_price_df)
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
            price_at_time = get_portfolio_price(dt_object, current_weights, price_data_cache)
            if not pd.isna(price_at_time):
                 portfolio_history.append({'timestamp': dt_object, 'total_value': cash + position_units * price_at_time})
            continue

        # 获取当前价格并执行开仓交易
        current_portfolio_price = get_portfolio_price(dt_object, current_weights, price_data_cache)
        
        if pd.isna(current_portfolio_price) or current_portfolio_price <= 0:
            continue

        trade_executed = False
        # --- 开多仓 ---
        if signal == 1:
            if cash >= TRADE_AMOUNT:
                units_to_buy = TRADE_AMOUNT / current_portfolio_price
                position_units += units_to_buy
                cash -= TRADE_AMOUNT
                scheduled_sells.append((dt_object + pd.Timedelta(hours=8), TRADE_AMOUNT))
                trade_executed = True
        
        # --- 开空仓 ---
        elif signal == -1:
            # 假设允许无保证金做空
            units_to_sell = TRADE_AMOUNT / current_portfolio_price
            position_units -= units_to_sell
            cash += TRADE_AMOUNT # 做空时现金增加
            scheduled_buys.append((dt_object + pd.Timedelta(hours=8), TRADE_AMOUNT))
            trade_executed = True

        # 如果执行了交易，则记录
        if trade_executed:
            current_value_at_trade = cash + position_units * current_portfolio_price
            profit = current_value_at_trade - INITIAL_CAPITAL
            trades.append({
                'timestamp': dt_object, 'signal': signal, 'price': current_portfolio_price,
                'trade_amount_usd': TRADE_AMOUNT if signal == 1 else -TRADE_AMOUNT,
                'position_units': position_units,
                'cash': cash, 'portfolio_value_at_trade': current_value_at_trade, 'pnl': profit
            })
            portfolio_history.append({'timestamp': dt_object, 'total_value': current_value_at_trade})
    
    print("\n--- 回测结束 ---")
    
    # 在结束时，处理所有剩余的计划任务 (如果有)
    if scheduled_sells or scheduled_buys:
        print("处理回测期结束后剩余的平仓任务...")
        final_timestamp = portfolio_history[-1]['timestamp']
        final_price = get_portfolio_price(final_timestamp, current_weights, price_data_cache)
        
        if not pd.isna(final_price):
            # 平多仓
            for _, sell_amount in scheduled_sells:
                if position_units > 0:
                    units_to_sell = min(sell_amount / final_price, position_units)
                    position_units -= units_to_sell
                    cash += units_to_sell * final_price
            # 平空仓
            for _, buy_amount in scheduled_buys:
                if position_units < 0 and cash >= buy_amount:
                    units_to_buy = buy_amount / final_price
                    position_units += units_to_buy
                    cash -= buy_amount
    
    # 7. 生成报告
    if not trades:
        print("回测期间没有发生任何交易。")
    else:
        trades_df = pd.DataFrame(trades)
        portfolio_history_df = pd.DataFrame(pd.DataFrame(portfolio_history).sort_values('timestamp').drop_duplicates('timestamp'))
        
        # 最终表现
        final_value = cash + position_units * get_portfolio_price(portfolio_history_df['timestamp'].iloc[-1], current_weights, price_data_cache)
        if pd.isna(final_value): # 如果最后价格无效，则取最近一次有效值
            final_value = portfolio_history_df['total_value'].iloc[-1]

        pnl = final_value - INITIAL_CAPITAL
        pnl_percent = (pnl / INITIAL_CAPITAL) * 100
        
        print(f"\n--- 回测表现摘要 ---")
        print(f"初始资本: ${INITIAL_CAPITAL:,.2f}")
        print(f"最终资产: ${final_value:,.2f}")
        print(f"总盈亏: ${pnl:,.2f} ({pnl_percent:+.2f}%)")
        print(f"总交易次数: {len(trades_df)}")

        generate_report(trades_df, portfolio_history_df, RUN_RESULT_DIR)

    print("\n--- 流程执行完毕。---")


