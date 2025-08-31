import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import os

OUTPUT_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitcoin_etf_flow.csv")
NORMALIZED_OUTPUT_CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bitcoin_etf_flow_normalized.csv")

def scrape_etf_flow_with_selenium():
    """
    Scrapes the Bitcoin ETF flow data from farside.co.uk using Selenium
    to handle dynamic content, and saves it to a CSV file.
    """
    url = "https://farside.co.uk/bitcoin-etf-flow-all-data/"

    print(f"Scraping data from the following address using Selenium: {url}")

    # Setup selenium webdriver
    options = webdriver.ChromeOptions()
    options.add_argument('--headless')  # Run in headless mode
    options.add_argument('--no-sandbox')
    options.add_argument('--disable-dev-shm-usage')
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

    driver = None
    try:
        # Use webdriver-manager to automatically handle the chromedriver
        service = ChromeService(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=options)
        
        driver.get(url)
        
        # Wait for the table to be present on the page
        wait = WebDriverWait(driver, 20)
        table_element = wait.until(EC.presence_of_element_located((By.CLASS_NAME, 'etf')))
        
        # Get the outer HTML of the table and use pandas to parse it
        table_html = table_element.get_attribute('outerHTML')
        df = pd.read_html(table_html)[0]
        
        os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)
        df.to_csv(OUTPUT_CSV_PATH, index=False)
        
        print(f"Data has been successfully scraped and saved to: {OUTPUT_CSV_PATH}")

    except Exception as e:
        print(f"An error occurred while scraping with Selenium: {e}")
    finally:
        if driver:
            driver.quit()

def normalize_etf_data():
    """
    Normalizes the data in the Bitcoin ETF Flow CSV file.
    - Converts date to YYYY-MM-DD format.
    - Converts bracketed numbers to negative floats.
    - Removes rows with invalid dates.
    - Removes rows where 'Total' flow is zero or empty.
    """
    if not os.path.exists(OUTPUT_CSV_PATH):
        print(f"File not found: {OUTPUT_CSV_PATH}")
        return

    print(f"Normalizing file: {OUTPUT_CSV_PATH}")
    df = pd.read_csv(OUTPUT_CSV_PATH)

    # Convert 'Date' column to datetime, coercing errors to NaT for non-date strings.
    df['Date'] = pd.to_datetime(df['Date'], format='%d %b %Y', errors='coerce')

    # Drop rows where 'Date' could not be parsed (is NaT).
    df.dropna(subset=['Date'], inplace=True)

    # Format the date to YYYY-MM-DD string.
    df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')

    # Normalize numbers in parentheses
    def convert_to_negative(value):
        if isinstance(value, str):
            # Remove commas and strip whitespace
            cleaned_value = value.replace(',', '').strip()
            if cleaned_value.startswith('(') and cleaned_value.endswith(')'):
                try:
                    # Extract number, convert to float, and make it negative
                    return -float(cleaned_value[1:-1])
                except (ValueError, TypeError):
                    # Return original value if conversion fails
                    return value
        return value

    # Apply the conversion to all columns except 'Date' and convert to numeric
    for col in df.columns:
        if col != 'Date':
            df[col] = df[col].apply(convert_to_negative)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Remove rows where 'Total' is 0 or NaN
    if 'Total' in df.columns:
        # Replace NaN in 'Total' with 0 and then filter out all rows where Total is 0.
        df = df[df['Total'].fillna(0) != 0]

    # Save the normalized data back to the CSV
    df.to_csv(NORMALIZED_OUTPUT_CSV_PATH, index=False)
    print(f"File has been successfully normalized and saved: {NORMALIZED_OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    scrape_etf_flow_with_selenium()
    normalize_etf_data()
