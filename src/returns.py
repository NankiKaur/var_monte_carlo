import numpy as np
import pandas as pd

def calculate_returns(prices_df):
    """
    Calculates daily log returns for the portfolio assets:
    R_t = ln(P_t / P_{t-1})
    """
    if not isinstance(prices_df, pd.DataFrame):
        raise TypeError("Input prices_df must be a pandas DataFrame.")
        
    if prices_df.empty:
        raise ValueError("Input prices_df is empty.")

    # Calculate log returns
    log_returns = np.log(prices_df / prices_df.shift(1)).dropna()
    return log_returns

def calculate_volatility(log_returns):
    """
    Calculates daily volatility and annualized volatility (assuming 252 trading days).
    """
    if not isinstance(log_returns, pd.DataFrame):
        raise TypeError("Input log_returns must be a pandas DataFrame.")
        
    if log_returns.empty:
        raise ValueError("Input log_returns is empty.")
        
    daily_vol = log_returns.std()
    # Annualize using sqrt(252)
    ann_vol = daily_vol * np.sqrt(252)
    
    return daily_vol, ann_vol
