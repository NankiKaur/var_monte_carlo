import os

# Portfolio Definition
# 5 stocks with uncorrelated sectors
TICKERS = ['AAPL', 'XOM', 'JPM', 'NVDA', 'JNJ']
WEIGHTS = [0.25, 0.20, 0.20, 0.20, 0.15]  # Sums to 1.0 (100%)

# Portfolio Financial Parameters
INITIAL_PORTFOLIO = 1000000.0  # $1,000,000 USD
NUM_SIMULATIONS = 10000
CONFIDENCE_LEVELS = [0.95, 0.99]
TIME_HORIZON = 1  # 1 day

# Directory and File Settings
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
PRICES_FILE = os.path.join(DATA_DIR, 'prices.csv')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
