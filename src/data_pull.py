import yfinance as yf
from src.config import TICKERS, PRICES_FILE

def pull_data(start_date='2018-07-01', end_date='2023-07-01'):
    """
    Basic function to download Adj Close data for tickers from Yahoo Finance.
    """
    print(f"Downloading historical data for {TICKERS}...")
    prices = yf.download(TICKERS, start=start_date, end=end_date)['Adj Close']
    prices.to_csv(PRICES_FILE)
    print(f"Prices saved to {PRICES_FILE}")
    return prices

if __name__ == '__main__':
    pull_data()
