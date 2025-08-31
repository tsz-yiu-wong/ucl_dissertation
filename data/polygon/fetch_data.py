import requests
import os
from dotenv import load_dotenv
import pandas as pd
import time

load_dotenv()

TICKER = "SPY"
RANGE = "30"
INTERVAL = "minute"
START_DATE = "2020-01-01"
END_DATE = "2021-01-01"
SORT = "asc"
LIMIT = 50000
API_KEY = os.getenv('POLYGON_API_KEY')

url = f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/range/{RANGE}/{INTERVAL}/{START_DATE}/{END_DATE}?adjusted=true&sort={SORT}&limit={LIMIT}"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}


current_url = url
request_count = 0
results_found = False

while current_url:
    request_count += 1
    
    print(f"Fetching data, request #{request_count}...")
    response = requests.get(current_url, headers=headers)
    response.raise_for_status()
    data = response.json()

    results = data.get('results')
    if results:
        results_found = True
        df = pd.DataFrame(results)
    
        df['Date'] = pd.to_datetime(df['t'], unit='ms')
        
        df.rename(columns={
            'o': 'Open',
            'h': 'High',
            'l': 'Low',
            'c': 'Close',
            'n': 'Number of Items',
            'v': 'Volume',
            'vw': 'Volume Weighted Average Price'
        }, inplace=True)
        
        output_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Number of Items', 'Volume', 'Volume Weighted Average Price']
        df = df[output_columns]

        output_filename = f"{TICKER}_{RANGE}{INTERVAL}_{START_DATE}_{END_DATE}_{request_count}.csv"
        df.to_csv(output_filename, index=False)
        print(f"Successfully saved page {request_count} to {output_filename}")

    current_url = data.get('next_url')
    
    if current_url:
        print("Found next_url, will fetch next page.")
        if request_count % 5 == 0:
            print("Made 5 requests, sleeping for 1 minute...")
            time.sleep(60)
    else:
        print("No more pages to fetch. Process finished.")

if not results_found:
    print("No results found.")
