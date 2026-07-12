import os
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

def plot_correlation_heatmap(log_returns, save_path=None):
    """
    Plots and optionally saves a correlation heatmap for the portfolio assets.
    """
    if not isinstance(log_returns, pd.DataFrame):
        raise TypeError("Input log_returns must be a pandas DataFrame.")
        
    # Calculate the correlation matrix
    corr_matrix = log_returns.corr()
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(8, 6))
    
    # Draw heatmap with correlation values, formatted to 2 decimal places
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        cmap='coolwarm', 
        vmin=-1, 
        vmax=1, 
        fmt=".4f", 
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'}
    )
    
    plt.title('Asset Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    if save_path:
        # Create directory if it does not exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Correlation heatmap saved to {save_path}")
    else:
        plt.show()

