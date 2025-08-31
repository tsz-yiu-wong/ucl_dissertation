import os
import requests
import pandas as pd
import dotenv
from datetime import datetime
import multiprocessing

dotenv.load_dotenv()

# --- 配置 ---
# API_KEY = os.getenv("BINANCE_API_KEY") # Public endpoints don't need API Key
SYMBOL_LIST = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "BNBUSDT", "SOLUSDT", "TRXUSDT", "DOGEUSDT", "ADAUSDT", "SUIUSDT", "BCHUSDT", "LINKUSDT", "AVAXUSDT", "XLMUSDT", "SHIBUSDT", "TONUSDT", "LTCUSDT", "HBARUSDT", "DOTUSDT", "UNIUSDT", "PEPEUSDT", "AAVEUSDT", "TAOUSDT", "APTUSDT", "NEARUSDT", "ICPUSDT", "ETCUSDT", "ONDOUSDT", "POLUSDT", "VETUSDT", "RENERUSDT"]
START_TIME = '2024-12-31 00:00:00'
START_TIME_UNIX = int(datetime.strptime(START_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)
END_TIME = '2025-08-31 23:59:59'
END_TIME_UNIX = int(datetime.strptime(END_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)

INTERVAL = '1h' 
LIMIT = 1000

OUTPUT_DIR_NAME = f"token_data_{INTERVAL}_{START_TIME.split(' ')[0].replace('-', '')}_{END_TIME.split(' ')[0].replace('-', '')}"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

API_BASE_URL = 'https://api4.binance.com'
ENDPOINT = '/api/v3/klines'

def fetch_binance_klines(symbol, output_path):
    """
    通过分页从 Binance API 获取K线数据。
    """
    all_data = []
    current_start_time = START_TIME_UNIX
    
    while current_start_time < END_TIME_UNIX:
        params = {
            'symbol': symbol,
            'startTime': current_start_time,
            'endTime': END_TIME_UNIX,
            'interval': INTERVAL,
            'limit': LIMIT,
        }

        print(f"正在为 {symbol} 获取数据，开始时间: {datetime.fromtimestamp(current_start_time / 1000)}...")
        
        try:
            response = requests.get(API_BASE_URL + ENDPOINT, params=params)
            response.raise_for_status()  # 如果状态码不是 200, 则引发HTTPError
            
            klines = response.json()
            
            if not klines:
                print(f"未找到 {symbol} 的更多数据。")
                break
                
            all_data.extend(klines)
            
            last_kline_close_time = klines[-1][6]
            current_start_time = last_kline_close_time + 1
            
            if last_kline_close_time >= END_TIME_UNIX:
                 print(f"已获取 {symbol} 的所有数据。")
                 break
        except Exception as e:
            print(f"为 {symbol} 请求数据时发生错误: {e}")
            if all_data:
                print(f"正在为 {symbol} 保存已获取的数据...")
                save_data_to_parquet(all_data, output_path)
            break
            
    return all_data

def save_data_to_parquet(data, filename):
    """
    将获取的数据保存到 Parquet 文件中。
    """
    if not data:
        print(f"没有数据可以保存到 {filename}。")
        return
        
    columns = [
        'open_time', 'open', 'high', 'low', 'close', 'volume', 
        'close_time', 'quote_asset_volume', 'number_of_trades', 
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ]
    df = pd.DataFrame(data, columns=columns)
    
    # 数据清洗和格式化
    if not df.empty:
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df = df.sort_values(by='open_time')
        df.set_index('open_time', inplace=True)
        
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume', 'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        df.drop(columns=['ignore', 'close_time'], inplace=True, errors='ignore')
    
    df = df.reset_index()
    df.to_parquet(filename)
    print(f"数据已保存至 {filename}")

def process_symbol(symbol):
    """
    处理单个代币的数据获取和保存。
    """
    output_file = f'{symbol.replace("USDT", "")}.parquet'
    output_path = os.path.join(CURRENT_DIR, OUTPUT_DIR_NAME, output_file)
    
    fetched_data = fetch_binance_klines(symbol, output_path)
    if fetched_data:
        save_data_to_parquet(fetched_data, output_path)

if __name__ == "__main__":
    # 确保输出目录存在
    token_data_dir = os.path.join(CURRENT_DIR, OUTPUT_DIR_NAME)
    if not os.path.exists(token_data_dir):
        os.makedirs(token_data_dir)

    # 使用所有可用的 CPU 核心
    num_processes = multiprocessing.cpu_count()
    print(f"检测到 {num_processes} 个 CPU 核心。将使用所有核心并行处理...")

    with multiprocessing.Pool(processes=num_processes) as pool:
        pool.map(process_symbol, SYMBOL_LIST)
    
    print("所有代币数据获取完成。")
