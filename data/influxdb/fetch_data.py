from influxdb_client_3 import InfluxDBClient3
import pandas as pd
import os

client = InfluxDBClient3(
    host="https://eu-central-1-1.aws.cloud2.influxdata.com",
    token="e52Yttou2JqT5l72hJKdoTqvHtzJLNA4dMUDq_pCDNuegkqOgz5EeERbmDxQGcqMqj9BMz8hIJ9MQ-BFyIVTBQ==",
    database="token_price"
)

symbols = ['BTC', 'ETH', 'XRP', 'BNB', 'SOL', 'DOGE', 'TRX', 'ADA', 'HYPE', 'XLM', 'SUI', 'LINK', 'BCH', 'AVAX', 'SHIB', 'LEO']

start_date_str = "2025-05-31"
end_date_str = "2025-07-24"

output_dir = "main_coins"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

for symbol in symbols:
    print(f"正在为 {symbol} 获取数据...")
    
    query = f"""SELECT
    MEAN(price_usd) AS price_usd,
    MEAN(percent_change_1h) AS percent_change_1h,
    MEAN(percent_change_24h) AS percent_change_24h,
    MEAN(percent_change_7d) AS percent_change_7d,
    MEAN(volume_24h) AS volume_24h,
    MEAN(volume_change_24h) AS volume_change_24h
FROM token_metrics
WHERE
    time >= '{start_date_str}T00:00:00Z' AND time <= '{end_date_str}T23:59:59Z' AND
    source = 'cmc' AND
    token_symbol = '{symbol}'
GROUP BY time(1m)
FILL(linear)"""

    try:
        table = client.query(query=query, language="influxql")
        df = table.to_pandas()

        if df.empty:
            print(f"未找到 {symbol} 的数据。")
            continue

        df_to_save = df[['time', 'price_usd', 'percent_change_1h', 'percent_change_24h', 'percent_change_7d', 'volume_24h', 'volume_change_24h']]

        start_date_file = start_date_str.replace('-', '')
        end_date_file = end_date_str.replace('-', '')
        filename = f"{symbol.lower()}_{start_date_file}_{end_date_file}.csv"
        filepath = os.path.join(output_dir, filename)
        
        df_to_save.to_csv(filepath, index=False)
        print(f"{symbol} 的数据已保存到 {filepath}")

    except Exception as e:
        print(f"为 {symbol} 获取数据时出错: {e}")