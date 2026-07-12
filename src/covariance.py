import pandas as pd
import numpy as np

def calculate_covariance(log_returns):
    """
    Computes the daily covariance matrix and the annualized covariance matrix
    based on 252 trading days.
    """
    if not isinstance(log_returns, pd.DataFrame):
        raise TypeError("Input log_returns must be a pandas DataFrame.")
        
    if log_returns.empty:
        raise ValueError("Input log_returns is empty.")
        
    # Calculate daily covariance matrix
    daily_cov = log_returns.cov()
    
    # Annualize covariance matrix by multiplying by 252
    ann_cov = daily_cov * 252
    
    return daily_cov, ann_cov
