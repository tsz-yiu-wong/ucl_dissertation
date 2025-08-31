import requests, json, time, os
from datetime import datetime, timezone, timedelta
import dotenv
import concurrent.futures

dotenv.load_dotenv()

API_KEY = os.getenv("COINDESK_API_KEY")
BASE_URL = "https://data-api.coindesk.com"

# GMT 00:00:00
START_TIME_STR = "2025-03-09T00:00:00Z"
END_TIME_STR = "2025-07-30T23:59:59Z"

COINS_CATEGORIES = "BTC,ETH,BNB,SOL,LINK"
MARKETS_CATEGORIES = "MARKET,TRADING,EXCHANGE,REGULATION,MINING,FORKS,TECHNOLOGY"
CATEGORIES = f"{COINS_CATEGORIES},{MARKETS_CATEGORIES}"
EXCLUDE_CATEGORIES = "SPONSORED"

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(CURRENT_DIR, "v2")

def fetch_news_for_day(current_day):
    day_start_ts = int(current_day.replace(hour=0, minute=0, second=0).timestamp())
    day_end_ts = int(current_day.replace(hour=23, minute=59, second=59).timestamp())

    # Create directory structure YYYYMM under OUTPUT_DIR
    year_month_dir = os.path.join(OUTPUT_DIR, current_day.strftime('%Y%m'))
    os.makedirs(year_month_dir, exist_ok=True)
    
    filepath = os.path.join(year_month_dir, f"{current_day.strftime('%Y%m%d')}.json")
    
    print(f"Fetching news for {current_day.strftime('%Y-%m-%d')}")

    all_articles_for_day = []
    current_ts_for_day = day_end_ts

    while current_ts_for_day > day_start_ts:
        url = f"{BASE_URL}/news/v1/article/list?lang=EN&limit=100&to_ts={current_ts_for_day}&categories={CATEGORIES}&exclude_categories={EXCLUDE_CATEGORIES}"
        parameters = {
            "api_key": API_KEY
        }

        try:
            response = requests.get(url, params=parameters)
            response.raise_for_status() 
            data = response.json()

            if "Data" not in data or not data["Data"]:
                # No more articles for this day.
                break

            articles = data["Data"]
            
            # Filter articles to be within the current day's range
            articles_in_range = [article for article in articles if article['PUBLISHED_ON'] >= day_start_ts]

            if not articles_in_range:
                # All fetched articles are before the start of the day.
                break
            
            all_articles_for_day.extend(articles_in_range)
            
            last_article_ts = articles_in_range[-1]['PUBLISHED_ON']

            current_ts_for_day = last_article_ts - 1 

            time.sleep(1) # Be nice to the API

        except requests.exceptions.RequestException as e:
            print(f"An error occurred on {current_day.strftime('%Y-%m-%d')}: {e}")
            break
        except json.JSONDecodeError:
            print(f"Failed to decode JSON response on {current_day.strftime('%Y-%m-%d')}.")
            break

    if all_articles_for_day:
        all_articles_for_day.sort(key=lambda x: x['PUBLISHED_ON'])
        with open(filepath, "w") as f:
            json.dump(all_articles_for_day, f, indent=4)
        print(f"Saved {len(all_articles_for_day)} articles to {filepath}")
    else:
        print(f"No news found for {current_day.strftime('%Y-%m-%d')}")

def fetch_and_save_news():
    
    start_date = datetime.strptime(START_TIME_STR, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    end_date = datetime.strptime(END_TIME_STR, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)

    days_to_fetch = []
    current_day = start_date
    while current_day <= end_date:
        days_to_fetch.append(current_day)
        current_day += timedelta(days=1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        executor.map(fetch_news_for_day, days_to_fetch)


if __name__ == "__main__":
    fetch_and_save_news()