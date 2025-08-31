import os
import requests
import pandas as pd
import dotenv
from datetime import datetime

dotenv.load_dotenv()

# --- Configuration ---
# API_KEY = os.getenv("BINANCE_API_KEY") # Public endpoints don't need API Key
SYMBOL = 'BTCUSDT'
START_TIME = '2024-12-31 00:00:00'
START_TIME_UNIX = int(datetime.strptime(START_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)
END_TIME = '2025-08-31 23:59:59'
END_TIME_UNIX = int(datetime.strptime(END_TIME, '%Y-%m-%d %H:%M:%S').timestamp() * 1000)

INTERVAL = '1h' 
LIMIT = 1000

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = f'{SYMBOL}_{INTERVAL}_{START_TIME.split(" ")[0].replace("-", "")}_{END_TIME.split(" ")[0].replace("-", "")}.parquet'
OUTPUT_PATH = os.path.join(CURRENT_DIR, OUTPUT_FILE)

API_BASE_URL = 'https://api4.binance.com'
ENDPOINT = '/api/v3/klines'

def fetch_binance_klines():
    """
    Fetches K-line data from the Binance API using pagination.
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

        print(f"Fetching data, start time: {datetime.fromtimestamp(current_start_time / 1000)}...")
        
        try:
            response = requests.get(API_BASE_URL + ENDPOINT, params=params)
            response.raise_for_status()  # If the status code is not 200, an HTTPError will be raised
            
            klines = response.json()
            
            if not klines:
                print("No more data found.")
                break
                
            all_data.extend(klines)
            
            last_kline_close_time = klines[-1][6]
            current_start_time = last_kline_close_time + 1
            
            if last_kline_close_time >= END_TIME_UNIX:
                 print("All data has been fetched.")
                 break
        except Exception as e:
            print(f"An error occurred while requesting data: {e}")
            if all_data:
                print("Saving the fetched data...")
                save_data_to_parquet(all_data, OUTPUT_PATH)
            break
            
    return all_data

def save_data_to_parquet(data, filename):
    """
    Saves the fetched data to a Parquet file.
    """
    if not data:
        print("No data to save.")
        return
        
    columns = [
        'open_time', 'open', 'high', 'low', 'close', 'volume', 
        'close_time', 'quote_asset_volume', 'number_of_trades', 
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ]
    df = pd.DataFrame(data, columns=columns)
    
    # Data cleaning and formatting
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
    print(f"Data saved to {filename}")

if __name__ == "__main__":
    fetched_data = fetch_binance_klines()
    if fetched_data:
        save_data_to_parquet(fetched_data, OUTPUT_PATH)
