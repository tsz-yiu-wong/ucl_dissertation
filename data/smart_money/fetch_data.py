import requests
import json
import pandas as pd
import os
import time
from datetime import datetime

START_TIME = "2025-05-01 00:00:00"
START_TIMESTAMP = int(datetime.strptime(START_TIME, '%Y-%m-%d %H:%M:%S').timestamp())
END_TIME = '2025-05-01 23:59:59'
END_TIMESTAMP = int(datetime.strptime(END_TIME, '%Y-%m-%d %H:%M:%S').timestamp())

PERIOD = "1m"

CHAIN = "ethereum"
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKEN_LIST_FILE = os.path.join(CURRENT_DIR, 'etheruem_list.txt')
OUTPUT_DIR = os.path.join(CURRENT_DIR, CHAIN)

os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_data(data_list, chain, token_address):
    """Saves the collected price data to a parquet file."""
    if not data_list:
        print(f"No data to save for {token_address}")
        return

    print(f"Saving {len(data_list)} data points for {token_address}...")
    
    df = pd.DataFrame(data_list)
    # Remove duplicates that might arise from paginating with inclusive timestamps
    df.drop_duplicates(subset=['timestamp'], keep='first', inplace=True)

    # Filter out any data beyond the end timestamp
    df = df[df['timestamp'] <= END_TIMESTAMP]

    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
    df['chain'] = chain
    df['token_address'] = token_address
    
    # Reorder columns
    df = df[['chain', 'token_address', 'timestamp', 'datetime', 'price']]
    
    output_file = os.path.join(OUTPUT_DIR, f"{token_address}.parquet")
    df.to_parquet(output_file, index=False)
    print(f"Data for {token_address} saved to {output_file}")


with open(TOKEN_LIST_FILE, 'r') as f:
    token_addresses = [line.strip() for line in f if line.strip()]

for token_address in token_addresses:
    print(f"--- Processing token: {token_address} ---")
    all_prices_data = []
    current_start_timestamp = START_TIMESTAMP

    try:
        while True:
            url = f"https://coins.llama.fi/chart/{CHAIN}:{token_address}?start={current_start_timestamp}&period={PERIOD}&span=1000"
            print(f"Fetching data from: {url}")
            
            response = requests.get(url)

            if response.status_code != 200:
                print(f"Error: Received status code {response.status_code} for {token_address}")
                print("Response content:")
                print(response.text)
                raise Exception(f"API request failed with status {response.status_code}")

            try:
                data = response.json()
            except json.JSONDecodeError:
                print(f"Error: Failed to decode JSON for {token_address}.")
                print("Response content:")
                print(response.text)
                raise Exception("JSON Decode Error")

            if not data.get('coins') or not list(data['coins'].keys()):
                print(f"Warning: 'coins' key not found or empty in response for {token_address}. Assuming no data for this token. Skipping.")
                break
                
            coin_key = list(data['coins'].keys())[0]
            prices_data = data['coins'][coin_key].get('prices', [])

            if not prices_data:
                print(f"No more price data for {token_address} after timestamp {current_start_timestamp}.")
                break
            
            all_prices_data.extend(prices_data)
            
            last_timestamp = prices_data[-1]['timestamp']
            last_datetime = pd.to_datetime(last_timestamp, unit='s', utc=True)
            print(f"Fetched {len(prices_data)} data points for {token_address}. Last data point is at {last_datetime}")

            if last_timestamp >= END_TIMESTAMP:
                print("Last timestamp exceeds END_TIMESTAMP. Finished fetching for this token.")
                break
            
            current_start_timestamp = last_timestamp
            
            time.sleep(1)  # Be polite to the API server

        save_data(all_prices_data, CHAIN, token_address)

    except Exception as e:
        print(f"\nAn error occurred while processing {token_address}: {e}")
        print("Saving progress before exiting...")
        save_data(all_prices_data, CHAIN, token_address)
        print("Exiting due to error.")
        exit()

print("\n--- All tokens processed successfully. ---")