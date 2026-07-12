import os
import time
import yfinance as yf
import pandas as pd
from src.config import TICKERS, PRICES_FILE, DATA_DIR

def pull_data(start_date='2018-07-01', end_date='2023-07-01', max_retries=3, backoff_factor=2):
    """
    Downloads historical prices for TICKERS individually with error handling,
    data validation, and automatic retries.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    prices_dict = {}
    
    for ticker in TICKERS:
        success = False
        for attempt in range(1, max_retries + 1):
            try:
                print(f"Downloading historical data for {ticker} (Attempt {attempt}/{max_retries})...")
                # Pull data for this specific ticker
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
                
                if data.empty:
                    raise ValueError(f"Downloaded dataset for {ticker} is empty.")
                
                # Check for 'Adj Close' or 'Close'
                if 'Adj Close' in data.columns:
                    series = data['Adj Close']
                elif 'Close' in data.columns:
                    series = data['Close']
                else:
                    # Fallback to the first column
                    series = data.iloc[:, 0]
                
                # Convert Series to single-dimensional if needed (sometimes it has multi-index)
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                
                prices_dict[ticker] = series
                success = True
                break
            except Exception as e:
                print(f"Error downloading {ticker} on attempt {attempt}: {e}")
                if attempt == max_retries:
                    raise RuntimeError(f"Failed to download data for {ticker} after maximum retries.") from e
                sleep_time = backoff_factor ** attempt
                print(f"Retrying in {sleep_time} seconds...")
                time.sleep(sleep_time)
                
        # Brief pause between tickers to avoid rate limiting
        time.sleep(0.5)

    # Combine all series into a single DataFrame
    prices = pd.DataFrame(prices_dict)
    
    # Check for missing values and fill them
    null_counts = prices.isnull().sum()
    if null_counts.sum() > 0:
        print("Warning: Missing values detected in the combined dataset:")
        print(null_counts)
        print("Forward-filling and backward-filling missing values...")
        prices = prices.ffill().bfill()
        
    # Check if there are still any nulls left
    if prices.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains unresolved missing values after cleaning.")

    # Save to file
    prices.to_csv(PRICES_FILE)
    print(f"Prices successfully saved to {PRICES_FILE}")
    print(f"Dataset summary statistics:\n{prices.describe()}")
    
    return prices

if __name__ == '__main__':
    pull_data()


