import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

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

def plot_var_distribution(portfolio_dollar_losses, mc_var_results, mc_cvar_results, save_path=None):
    """
    Plots a histogram of portfolio scenario dollar losses with 95% and 99% VaR and CVaR markers.
    """
    plt.figure(figsize=(11, 6))
    
    # Plot histogram of dollar losses
    sns.histplot(portfolio_dollar_losses, kde=True, color='royalblue', stat='density', alpha=0.6)
    
    # Custom colors and styles for confidence levels
    colors = {0.95: '#ff7f0e', 0.99: '#d62728'}
    
    for cl in mc_var_results.keys():
        var_val = mc_var_results[cl]
        cvar_val = mc_cvar_results[cl]
        
        # Draw vertical lines for VaR and CVaR
        plt.axvline(var_val, color=colors[cl], linestyle='--', linewidth=2,
                    label=f'{int(cl*100)}% 1-Day VaR: ${var_val:,.2f}')
        plt.axvline(cvar_val, color=colors[cl], linestyle=':', linewidth=2,
                    label=f'{int(cl*100)}% 1-Day CVaR (ES): ${cvar_val:,.2f}')
        
    plt.title('Distribution of Portfolio 1-Day Simulated Dollar Losses', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Portfolio Dollar Loss ($)', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.grid(True, alpha=0.3, linestyle=':')
    plt.legend(loc='upper right', fontsize=10)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"VaR loss distribution plot saved to {save_path}")
    else:
        plt.show()



