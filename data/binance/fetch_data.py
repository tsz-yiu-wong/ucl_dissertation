import os
import requests
import pandas as pd
import dotenv
from datetime import datetime

dotenv.load_dotenv()

# --- 配置 ---
# API_KEY = os.getenv("BINANCE_API_KEY") # Public endpoints don't need API Key
SYMBOL = 'ETHUSDT'
START_TIME = '2025-01-01 00:00:00'
START_TIME_UNIX = int(datetime.strptime(START_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)
END_TIME = '2025-07-28 00:00:00'
END_TIME_UNIX = int(datetime.strptime(END_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)

INTERVAL = '1d'  # 可选值: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M
LIMIT = 1000

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = f'{SYMBOL}_{INTERVAL}_{START_TIME.split(" ")[0].replace("-", "")}_{END_TIME.split(" ")[0].replace("-", "")}.csv'
OUTPUT_PATH = os.path.join(CURRENT_DIR, OUTPUT_FILE)

API_BASE_URL = 'https://api4.binance.com'
ENDPOINT = '/api/v3/klines'

def fetch_binance_klines():
    """
    通过分页从 Binance API 获取K线数据。
    """
    all_data = []
    current_start_time = START_TIME_UNIX
    
    while current_start_time < END_TIME_UNIX:
        params = {
            'symbol': SYMBOL,
            'startTime': current_start_time,
            'endTime': END_TIME_UNIX,
            'interval': INTERVAL,
            'limit': LIMIT,
        }

        print(f"正在获取数据，开始时间: {datetime.fromtimestamp(current_start_time / 1000)}...")
        
        try:
            response = requests.get(API_BASE_URL + ENDPOINT, params=params)
            response.raise_for_status()  # 如果状态码不是 200, 则引发HTTPError
            
            klines = response.json()
            
            if not klines:
                print("未找到更多数据。")
                break
                
            all_data.extend(klines)
            
            last_kline_close_time = klines[-1][6]
            current_start_time = last_kline_close_time + 1
            
            if last_kline_close_time >= END_TIME_UNIX:
                 print("已获取所有数据。")
                 break
        except requests.exceptions.RequestException as e:
            print(f"请求数据时发生错误: {e}")
            break
            
    return all_data

def save_data_to_csv(data, filename):
    """
    将获取的数据保存到 CSV 文件中。
    """
    if not data:
        print("没有数据可以保存。")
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
    
    df.to_csv(filename)
    print(f"数据已保存至 {filename}")

if __name__ == "__main__":
    fetched_data = fetch_binance_klines()
    if fetched_data:
        save_data_to_csv(fetched_data, OUTPUT_PATH)
