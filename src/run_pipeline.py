import os
import pandas as pd
import numpy as np

# Import our custom modules
from src.config import TICKERS, WEIGHTS, INITIAL_PORTFOLIO, NUM_SIMULATIONS, PRICES_FILE, REPORTS_DIR
from src.data_pull import pull_data
from src.returns import calculate_returns, calculate_volatility
from src.covariance import calculate_covariance, plot_correlation_heatmap
from src.monte_carlo import run_monte_carlo, simulate_paths
from src.var_report import (
    calculate_parametric_var, 
    calculate_historical_var, 
    calculate_monte_carlo_var, 
    calculate_expected_shortfall,
    plot_var_distribution,
    plot_fan_chart
)

def run_pipeline():
    print("="*60)
    print("      QUANTITATIVE PORTFOLIO RISK PIPELINE (VaR Model)")
    print("="*60)
    
    # 1. Fetch/load historical pricing data
    if not os.path.exists(PRICES_FILE):
        print("Dataset not found. Fetching historical data...")
        prices_df = pull_data()
    else:
        print(f"Loading historical prices from {PRICES_FILE}...")
        prices_df = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
        
    print(f"Loaded prices for {len(prices_df.columns)} assets over {len(prices_df)} dates.")
    
    # 2. Compute returns and volatility
    print("\nCalculating portfolio daily log returns...")
    log_returns = calculate_returns(prices_df)
    
    daily_vol, ann_vol = calculate_volatility(log_returns)
    print("\nAnnualized Volatility per Asset:")
    for ticker in TICKERS:
        print(f"  {ticker}: {ann_vol[ticker]*100:.2f}%")
        
    # 3. Covariance and Heatmap
    print("\nComputing asset covariance matrices...")
    daily_cov, ann_cov = calculate_covariance(log_returns)
    
    heatmap_path = os.path.join(REPORTS_DIR, 'correlation_heatmap.png')
    plot_correlation_heatmap(log_returns, save_path=heatmap_path)
    
    # 4. Benchmarking VaR Methods
    print("\nCalculating Parametric (Variance-Covariance) VaR...")
    parametric_var = calculate_parametric_var(log_returns, WEIGHTS, INITIAL_PORTFOLIO)
    
    print("Calculating Historical Simulation VaR...")
    historical_var, historical_losses = calculate_historical_var(log_returns, WEIGHTS, INITIAL_PORTFOLIO)
    
    # 5. Run Monte Carlo Simulation
    print(f"\nRunning Monte Carlo Simulation ({NUM_SIMULATIONS:,} scenarios)...")
    sim_returns, sim_values, mc_losses = run_monte_carlo(log_returns, WEIGHTS, INITIAL_PORTFOLIO, NUM_SIMULATIONS)
    
    # 6. Calculate Monte Carlo VaR and CVaR
    mc_var = calculate_monte_carlo_var(mc_losses)
    mc_cvar = calculate_expected_shortfall(mc_losses, mc_var)
    
    # Print results summary table
    print("\n" + "="*50)
    print(f"   VALUE AT RISK (VaR) REPORT SUMMARY")
    print(f"   Initial Portfolio Value: ${INITIAL_PORTFOLIO:,.2f}")
    print("="*50)
    
    print("\n95% Confidence Level (1-Day):")
    print(f"  - Parametric VaR:      ${parametric_var[0.95]:,.2f}")
    print(f"  - Historical VaR:      ${historical_var[0.95]:,.2f}")
    print(f"  - Monte Carlo VaR:     ${mc_var[0.95]:,.2f}")
    print(f"  - Monte Carlo CVaR:    ${mc_cvar[0.95]:,.2f}")
    
    print("\n99% Confidence Level (1-Day):")
    print(f"  - Parametric VaR:      ${parametric_var[0.99]:,.2f}")
    print(f"  - Historical VaR:      ${historical_var[0.99]:,.2f}")
    print(f"  - Monte Carlo VaR:     ${mc_var[0.99]:,.2f}")
    print(f"  - Monte Carlo CVaR:    ${mc_cvar[0.99]:,.2f}")
    print("="*50)
    
    # 7. Generate Loss Distribution Plot
    dist_plot_path = os.path.join(REPORTS_DIR, 'var_loss_distribution.png')
    plot_var_distribution(mc_losses, mc_var, mc_cvar, save_path=dist_plot_path)
    
    # 8. Multi-day Scenario Projection and Fan Chart
    print("\nSimulating 30-day projection paths (100 scenarios)...")
    paths = simulate_paths(log_returns, WEIGHTS, days=30, num_simulations=100, initial_portfolio=INITIAL_PORTFOLIO)
    fan_chart_path = os.path.join(REPORTS_DIR, 'portfolio_fan_chart.png')
    plot_fan_chart(paths, save_path=fan_chart_path)
    
    print(f"\nAll report assets successfully written to: {REPORTS_DIR}")
    print("="*60)

if __name__ == '__main__':
    run_pipeline()
