import requests, json, time, os
from datetime import datetime, timezone, timedelta
import dotenv
import concurrent.futures

dotenv.load_dotenv()

API_KEY = os.getenv("COINDESK_API_KEY")
BASE_URL = "https://data-api.coindesk.com"

# GMT 00:00:00
START_TIME_STR = "2024-01-01T00:00:00Z"
END_TIME_STR = "2025-08-31T23:59:59Z"

TOKEN_LIST = ["BTC", "ETH", "XRP", "BNB", "SOL", "TRX", "DOGE", "ADA", "SUI", "BCH", "LINK", "AVAX", "XLM", "SHIB", "TON", "LTC", "HBAR", "DOT", "UNI", "PEPE", "AAVE", "TAO", "APT", "NEAR", "ICP", "ETC", "ONDO", "POL", "VET", "RENER"]

EXCLUDE_CATEGORIES = "SPONSORED"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "v3")

def fetch_news_for_token_and_month(args):
    token, month_start = args
    
    # Determine the end of the month
    year = month_start.year
    month = month_start.month
    if month == 12:
        next_month_start = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        next_month_start = datetime(year, month + 1, 1, tzinfo=timezone.utc)
    month_end = next_month_start - timedelta(seconds=1)

    month_start_ts = int(month_start.timestamp())
    month_end_ts = int(month_end.timestamp())

    # Create directory structure v3/{token}
    token_dir = os.path.join(OUTPUT_DIR, token)
    os.makedirs(token_dir, exist_ok=True)
    
    filepath = os.path.join(token_dir, f"{token}_{month_start.strftime('%Y%m')}.json")
    
    print(f"Fetching news for {token} for {month_start.strftime('%Y-%m')}")

    all_articles_for_month = []
    current_ts_for_month = month_end_ts

    while current_ts_for_month > month_start_ts:
        url = f"{BASE_URL}/news/v1/article/list?lang=EN&limit=100&to_ts={current_ts_for_month}&categories={token}&exclude_categories={EXCLUDE_CATEGORIES}"
        parameters = {
            "api_key": API_KEY
        }

        try:
            response = requests.get(url, params=parameters)
            response.raise_for_status() 
            data = response.json()

            if "Data" not in data or not data["Data"]:
                # No more articles for this month.
                break

            articles = data["Data"]
            
            # Filter articles to be within the current month's range
            articles_in_range = [article for article in articles if article['PUBLISHED_ON'] >= month_start_ts]

            if not articles_in_range:
                # All fetched articles are before the start of the month.
                break
            
            all_articles_for_month.extend(articles_in_range)
            
            last_article_ts = articles_in_range[-1]['PUBLISHED_ON']

            current_ts_for_month = last_article_ts - 1 

            time.sleep(1) # Be nice to the API

        except requests.exceptions.RequestException as e:
            print(f"An error occurred for {token} on {month_start.strftime('%Y-%m')}: {e}")
            break
        except json.JSONDecodeError:
            print(f"Failed to decode JSON response for {token} on {month_start.strftime('%Y-%m')}.")
            break

    if all_articles_for_month:
        all_articles_for_month.sort(key=lambda x: x['PUBLISHED_ON'])
        with open(filepath, "w") as f:
            json.dump(all_articles_for_month, f, indent=4)
        print(f"Saved {len(all_articles_for_month)} articles for {token} to {filepath}")
    else:
        print(f"No news found for {token} for {month_start.strftime('%Y-%m')}")

def fetch_and_save_news():
    
    start_date = datetime.strptime(START_TIME_STR, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    end_date = datetime.strptime(END_TIME_STR, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

    tasks = []
    for token in TOKEN_LIST:
        current_month = datetime(start_date.year, start_date.month, 1, tzinfo=timezone.utc)
        while current_month <= end_date:
            tasks.append((token, current_month))
            year = current_month.year
            month = current_month.month
            if month == 12:
                year += 1
                month = 1
            else:
                month += 1
            current_month = datetime(year, month, 1, tzinfo=timezone.utc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        executor.map(fetch_news_for_token_and_month, tasks)


if __name__ == "__main__":
    fetch_and_save_news()