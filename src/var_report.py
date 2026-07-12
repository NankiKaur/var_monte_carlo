import numpy as np
import pandas as pd
import scipy.stats as stats

def calculate_parametric_var(log_returns, weights, initial_portfolio=1000000.0, confidence_levels=[0.95, 0.99]):
    """
    Calculates 1-day Value at Risk (VaR) using the Parametric (Variance-Covariance) method.
    Formula: VaR = Portfolio_Value * (Z_alpha * Portfolio_Sigma - Portfolio_Mu)
    """
    w = np.array(weights)
    
    # Calculate daily mean returns and covariance matrix
    mean_returns = log_returns.mean().values
    cov_matrix = log_returns.cov().values
    
    # Portfolio expected return and standard deviation
    port_mean = np.dot(w, mean_returns)
    port_stdev = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
    
    results = {}
    for cl in confidence_levels:
        z_score = stats.norm.ppf(cl)
        # Linear VaR approximation
        var_pct = z_score * port_stdev - port_mean
        var_dollar = initial_portfolio * var_pct
        results[cl] = var_dollar
        
    return results

def calculate_historical_var(log_returns, weights, initial_portfolio=1000000.0, confidence_levels=[0.95, 0.99]):
    """
    Calculates 1-day Value at Risk (VaR) using the Historical Simulation method.
    """
    w = np.array(weights)
    
    # Historical portfolio daily log returns
    historical_port_returns = log_returns.dot(w)
    
    # Historical daily dollar losses
    historical_losses = initial_portfolio * (1 - np.exp(historical_port_returns))
    
    results = {}
    for cl in confidence_levels:
        # Percentile calculation
        var_dollar = np.percentile(historical_losses, cl * 100)
        results[cl] = var_dollar
        
    return results, historical_losses

def calculate_monte_carlo_var(portfolio_dollar_losses, confidence_levels=[0.95, 0.99]):
    """
    Calculates 1-day Value at Risk (VaR) from simulated dollar losses.
    """
    results = {}
    for cl in confidence_levels:
        # VaR is the percentile of the simulated losses
        var_dollar = np.percentile(portfolio_dollar_losses, cl * 100)
        results[cl] = var_dollar
        
    return results

def calculate_expected_shortfall(portfolio_dollar_losses, var_results):
    """
    Calculates 1-day Expected Shortfall (CVaR / Conditional VaR) from simulated dollar losses.
    Expected Shortfall represents the average loss in the worst-case (1 - confidence_level) scenarios.
    """
    results = {}
    for cl, var_dollar in var_results.items():
        # Extract losses that are greater than or equal to the VaR threshold
        tail_losses = portfolio_dollar_losses[portfolio_dollar_losses >= var_dollar]
        results[cl] = np.mean(tail_losses)
        
    return results


