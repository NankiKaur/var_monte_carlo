import numpy as np
import pandas as pd

def compute_cholesky(cov_matrix):
    """
    Computes the Cholesky decomposition of a covariance matrix.
    L @ L.T = Covariance Matrix.
    """
    if isinstance(cov_matrix, pd.DataFrame):
        cov_matrix_vals = cov_matrix.values
    else:
        cov_matrix_vals = np.asarray(cov_matrix)
        
    try:
        L = np.linalg.cholesky(cov_matrix_vals)
        return L
    except np.linalg.LinAlgError as e:
        # Handle non-positive-definite covariance matrices (e.g. by adding small value to diagonal)
        print("Warning: Covariance matrix is not positive definite. Applying regularization...")
        reg_cov = cov_matrix_vals + np.eye(cov_matrix_vals.shape[0]) * 1e-8
        return np.linalg.cholesky(reg_cov)

def run_monte_carlo(log_returns, weights, initial_portfolio=1000000.0, num_simulations=10000):
    """
    Simulates 1-day portfolio returns and losses using a Monte Carlo simulation.
    Preserves asset correlations via Cholesky decomposition.
    """
    num_assets = len(weights)
    w = np.array(weights)
    
    # Calculate asset mean returns (expected daily return)
    mean_returns = log_returns.mean().values
    
    # Calculate daily covariance matrix
    daily_cov = log_returns.cov().values
    
    # Perform Cholesky decomposition
    L = compute_cholesky(daily_cov)
    
    # Generate independent standard normal random variables
    random_normals = np.random.normal(size=(num_assets, num_simulations))
    
    # Transform random variables to be correlated: R_sim = mean + L @ Z
    simulated_asset_returns = mean_returns.reshape(-1, 1) + L @ random_normals
    
    # Calculate portfolio simulated daily returns: sum(w_i * R_i)
    portfolio_sim_returns = np.dot(w, simulated_asset_returns)
    
    # Project end value: V_t = V_0 * exp(R_port)
    portfolio_sim_values = initial_portfolio * np.exp(portfolio_sim_returns)
    
    # Dollar loss: V_0 - V_t (positive value represents loss)
    portfolio_dollar_losses = initial_portfolio - portfolio_sim_values
    
    return portfolio_sim_returns, portfolio_sim_values, portfolio_dollar_losses

def simulate_paths(log_returns, weights, days=30, num_simulations=100, initial_portfolio=1000000.0):
    """
    Simulates multi-day portfolio value projection paths.
    Returns: numpy array of shape (days + 1, num_simulations)
    """
    num_assets = len(weights)
    w = np.array(weights)
    mean_returns = log_returns.mean().values
    daily_cov = log_returns.cov().values
    L = compute_cholesky(daily_cov)
    
    # Initialize array to store portfolio value paths
    paths = np.zeros((days + 1, num_simulations))
    paths[0] = initial_portfolio
    
    for t in range(1, days + 1):
        # Generate correlated daily asset returns
        random_normals = np.random.normal(size=(num_assets, num_simulations))
        correlated_returns = mean_returns.reshape(-1, 1) + L @ random_normals
        
        # Calculate daily portfolio return
        portfolio_return = np.dot(w, correlated_returns)
        
        # Update portfolio value
        paths[t] = paths[t - 1] * np.exp(portfolio_return)
        
    return paths

