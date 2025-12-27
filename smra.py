"""
================================================================================
STOCK MARKET RISK ANALYSIS PROJECT
================================================================================
Course: Computer Science / Artificial Intelligence
Topic: Financial Risk Quantification using Historical Stock Data

PROJECT OVERVIEW:
This project analyzes the risk associated with investing in a particular stock
by computing several well-known financial risk metrics. Unlike predictive models,
this project focuses on understanding and quantifying past volatility and potential
losses based on historical price movements.

KEY CONCEPTS:
- Daily Returns: Percentage change in stock price from one day to the next
- Volatility: Standard deviation of returns (measure of price fluctuation)
- Value at Risk (VaR): Maximum expected loss over a time period at a given confidence level
- Conditional Value at Risk (CVaR): Expected loss given that VaR threshold is exceeded
- Maximum Drawdown: Largest peak-to-trough decline in portfolio value

LIBRARIES USED:
- yfinance: Download historical stock data from Yahoo Finance
- pandas: Data manipulation and analysis
- numpy: Numerical computations
- matplotlib/seaborn: Data visualization
- scipy: Statistical functions

AUTHOR: [Student Name]
DATE: [Submission Date]
================================================================================
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta

# Set plot style for better visualization
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def fetch_stock_data(ticker, start_date, end_date):
    """
    Download historical stock price data from Yahoo Finance.
    
    Parameters:
    - ticker: Stock symbol (e.g., 'AAPL', 'GOOGL')
    - start_date: Start date in 'YYYY-MM-DD' format
    - end_date: End date in 'YYYY-MM-DD' format
    
    Returns:
    - DataFrame with stock price data
    """
    print(f"\n{'='*70}")
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    print(f"{'='*70}")
    
    try:
        # Download stock data using yfinance - use Ticker object for better compatibility
        ticker_obj = yf.Ticker(ticker)
        stock_data = ticker_obj.history(start=start_date, end=end_date)
        
        if stock_data.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Rename 'Close' to 'Adj Close' if it doesn't exist (for consistency)
        if 'Adj Close' not in stock_data.columns and 'Close' in stock_data.columns:
            stock_data['Adj Close'] = stock_data['Close']
        
        print(f"✓ Successfully fetched {len(stock_data)} trading days of data\n")
        return stock_data
    
    except Exception as e:
        print(f"✗ Error fetching data: {e}")
        return None


def calculate_daily_returns(stock_data):
    """
    Calculate daily percentage returns from closing prices.
    
    Daily Return = (Price_today - Price_yesterday) / Price_yesterday
    
    Parameters:
    - stock_data: DataFrame with stock prices
    
    Returns:
    - Series of daily returns
    """
    # Use adjusted close price for accurate returns (accounts for splits/dividends)
    daily_returns = stock_data['Adj Close'].pct_change()
    
    # Remove the first NaN value (no previous day to compare)
    daily_returns = daily_returns.dropna()
    
    return daily_returns


def calculate_volatility(returns, annualize=True):
    """
    Calculate volatility (standard deviation of returns).
    
    Volatility measures the degree of variation in returns over time.
    Higher volatility = higher risk.
    
    Parameters:
    - returns: Series of daily returns
    - annualize: If True, convert daily volatility to annual volatility
    
    Returns:
    - Volatility value (as a decimal)
    """
    # Standard deviation of returns
    daily_vol = returns.std()
    
    if annualize:
        # Annualize by multiplying by sqrt(252) - typical trading days per year
        annual_vol = daily_vol * np.sqrt(252)
        return annual_vol
    
    return daily_vol


def calculate_var_historical(returns, confidence_level=0.95):
    """
    Calculate Value at Risk using the Historical Method.
    
    VaR answers: "What is the maximum loss I can expect with X% confidence?"
    Historical VaR uses actual past returns to determine the threshold.
    
    Parameters:
    - returns: Series of daily returns
    - confidence_level: Confidence level (e.g., 0.95 for 95%)
    
    Returns:
    - VaR value (as a positive percentage)
    """
    # Find the percentile corresponding to the loss threshold
    # For 95% confidence, we look at the 5th percentile (worst 5% of days)
    var = np.percentile(returns, (1 - confidence_level) * 100)
    
    # Return as positive value for easier interpretation
    return abs(var)


def calculate_var_parametric(returns, confidence_level=0.95):
    """
    Calculate Value at Risk using the Parametric (Variance-Covariance) Method.
    
    This method assumes returns follow a normal distribution.
    VaR = mean - (z-score * standard deviation)
    
    Parameters:
    - returns: Series of daily returns
    - confidence_level: Confidence level (e.g., 0.95 for 95%)
    
    Returns:
    - VaR value (as a positive percentage)
    """
    # Mean and standard deviation of returns
    mean = returns.mean()
    std = returns.std()
    
    # Z-score for the given confidence level (e.g., 1.645 for 95%)
    z_score = stats.norm.ppf(1 - confidence_level)
    
    # Calculate VaR
    var = mean + z_score * std  # z_score is negative, so this is mean - |z|*std
    
    # Return as positive value
    return abs(var)


def calculate_cvar(returns, confidence_level=0.95):
    """
    Calculate Conditional Value at Risk (CVaR), also known as Expected Shortfall.
    
    CVaR answers: "If losses exceed VaR, what is the expected loss?"
    It's the average of all losses that exceed the VaR threshold.
    
    Parameters:
    - returns: Series of daily returns
    - confidence_level: Confidence level (e.g., 0.95 for 95%)
    
    Returns:
    - CVaR value (as a positive percentage)
    """
    # First, find the VaR threshold
    var_threshold = -calculate_var_historical(returns, confidence_level)
    
    # Find all returns worse than VaR threshold
    worst_returns = returns[returns <= var_threshold]
    
    # Calculate the average of these worst returns
    cvar = worst_returns.mean()
    
    # Return as positive value
    return abs(cvar)


def calculate_maximum_drawdown(stock_data):
    """
    Calculate the Maximum Drawdown (largest peak-to-trough decline).
    
    Drawdown measures the decline from a historical peak in cumulative returns.
    Maximum Drawdown is the worst observed loss from a peak to a subsequent trough.
    
    Parameters:
    - stock_data: DataFrame with stock prices
    
    Returns:
    - Tuple of (max_drawdown, drawdown_series)
    """
    # Use adjusted close prices
    prices = stock_data['Adj Close']
    
    # Calculate cumulative maximum (running peak)
    cumulative_max = prices.cummax()
    
    # Calculate drawdown as percentage decline from peak
    drawdown = (prices - cumulative_max) / cumulative_max
    
    # Maximum drawdown is the minimum value (most negative)
    max_drawdown = drawdown.min()
    
    return abs(max_drawdown), drawdown


def calculate_rolling_volatility(returns, window=30):
    """
    Calculate rolling volatility over a specified window.
    
    This shows how volatility changes over time rather than a single value.
    
    Parameters:
    - returns: Series of daily returns
    - window: Number of days for rolling window
    
    Returns:
    - Series of rolling volatility values
    """
    # Calculate rolling standard deviation and annualize
    rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
    
    return rolling_vol


def print_risk_summary(ticker, returns, var_hist, var_param, cvar, volatility, max_dd, confidence_level=0.95):
    """
    Print a formatted risk analysis summary report.
    
    Parameters:
    - ticker: Stock symbol
    - returns: Series of daily returns
    - var_hist: Historical VaR value
    - var_param: Parametric VaR value
    - cvar: CVaR value
    - volatility: Annual volatility
    - max_dd: Maximum drawdown
    - confidence_level: Confidence level used
    """
    print(f"\n{'='*70}")
    print(f"RISK ANALYSIS SUMMARY FOR {ticker}")
    print(f"{'='*70}")
    print(f"Analysis Period: {len(returns)} trading days")
    print(f"Confidence Level: {confidence_level*100}%")
    print(f"{'-'*70}")
    
    print(f"\n1. RETURN STATISTICS:")
    print(f"   Mean Daily Return:        {returns.mean()*100:>8.3f}%")
    print(f"   Std Dev (Daily):          {returns.std()*100:>8.3f}%")
    print(f"   Best Day:                 {returns.max()*100:>8.3f}%")
    print(f"   Worst Day:                {returns.min()*100:>8.3f}%")
    
    print(f"\n2. VOLATILITY:")
    print(f"   Annual Volatility:        {volatility*100:>8.2f}%")
    print(f"   → Higher volatility indicates higher risk")
    
    print(f"\n3. VALUE AT RISK (VaR) at {confidence_level*100}% confidence:")
    print(f"   Historical VaR:           {var_hist*100:>8.3f}%")
    print(f"   Parametric VaR:           {var_param*100:>8.3f}%")
    print(f"   → Interpretation: On the worst {(1-confidence_level)*100}% of days,")
    print(f"     you can expect to lose at least this much")
    
    print(f"\n4. CONDITIONAL VALUE AT RISK (CVaR):")
    print(f"   CVaR (Expected Shortfall): {cvar*100:>7.3f}%")
    print(f"   → Average loss when VaR threshold is exceeded")
    
    print(f"\n5. MAXIMUM DRAWDOWN:")
    print(f"   Max Drawdown:             {max_dd*100:>8.2f}%")
    print(f"   → Largest peak-to-trough decline observed")
    
    print(f"\n{'='*70}")
    print(f"RISK ASSESSMENT:")
    if volatility > 0.40:
        risk_level = "VERY HIGH"
    elif volatility > 0.25:
        risk_level = "HIGH"
    elif volatility > 0.15:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"
    
    print(f"Overall Risk Level: {risk_level}")
    print(f"{'='*70}\n")


def plot_price_trend(stock_data, ticker):
    """
    Plot the historical price trend of the stock.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(stock_data.index, stock_data['Adj Close'], linewidth=2, color='#2E86AB')
    plt.title(f'{ticker} - Historical Price Trend', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Adjusted Close Price ($)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_returns_histogram(returns, ticker, var_hist, confidence_level):
    """
    Plot histogram of daily returns with VaR threshold marked.
    """
    plt.figure(figsize=(12, 5))
    
    # Create histogram
    plt.hist(returns, bins=50, alpha=0.7, color='#A23B72', edgecolor='black')
    
    # Add vertical line for VaR threshold
    var_threshold = -var_hist
    plt.axvline(var_threshold, color='red', linestyle='--', linewidth=2, 
                label=f'VaR ({confidence_level*100}%): {var_hist*100:.2f}%')
    
    # Add vertical line for mean
    plt.axvline(returns.mean(), color='green', linestyle='--', linewidth=2,
                label=f'Mean: {returns.mean()*100:.2f}%')
    
    plt.title(f'{ticker} - Distribution of Daily Returns', fontsize=16, fontweight='bold')
    plt.xlabel('Daily Return (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()


def plot_rolling_volatility(returns, rolling_vol, ticker, window):
    """
    Plot rolling volatility over time.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(rolling_vol.index, rolling_vol * 100, linewidth=2, color='#F18F01')
    plt.title(f'{ticker} - Rolling {window}-Day Volatility (Annualized)', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Volatility (%)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def plot_drawdown(drawdown_series, ticker):
    """
    Plot the drawdown curve showing decline from peaks.
    """
    plt.figure(figsize=(12, 5))
    plt.fill_between(drawdown_series.index, drawdown_series * 100, 0, 
                     alpha=0.5, color='#C73E1D')
    plt.plot(drawdown_series.index, drawdown_series * 100, linewidth=2, color='#8B0000')
    plt.title(f'{ticker} - Drawdown from Peak', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Drawdown (%)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()


def main():
    """
    Main function to orchestrate the risk analysis workflow.
    """
    print("\n" + "="*70)
    print("STOCK MARKET RISK ANALYSIS TOOL")
    print("="*70)
    
    # User inputs
    ticker = input("\nEnter stock ticker symbol (e.g., AAPL, GOOGL, MSFT): ").upper()
    
    print("\nEnter date range for analysis:")
    start_date = input("Start date (YYYY-MM-DD) or press Enter for 1 year ago: ")
    end_date = input("End date (YYYY-MM-DD) or press Enter for today: ")
    
    # Set default dates if not provided
    if not start_date:
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    if not end_date:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    # Confidence level for VaR and CVaR
    confidence_level = 0.95
    
    # Step 1: Fetch stock data
    stock_data = fetch_stock_data(ticker, start_date, end_date)
    if stock_data is None:
        return
    
    # Step 2: Calculate daily returns
    returns = calculate_daily_returns(stock_data)
    
    # Step 3: Calculate risk metrics
    print("Calculating risk metrics...")
    
    volatility = calculate_volatility(returns, annualize=True)
    var_hist = calculate_var_historical(returns, confidence_level)
    var_param = calculate_var_parametric(returns, confidence_level)
    cvar = calculate_cvar(returns, confidence_level)
    max_dd, drawdown_series = calculate_maximum_drawdown(stock_data)
    rolling_vol = calculate_rolling_volatility(returns, window=30)
    
    # Step 4: Print risk summary
    print_risk_summary(ticker, returns, var_hist, var_param, cvar, 
                      volatility, max_dd, confidence_level)
    
    # Step 5: Generate visualizations
    print("Generating visualizations...\n")
    
    plot_price_trend(stock_data, ticker)
    plot_returns_histogram(returns, ticker, var_hist, confidence_level)
    plot_rolling_volatility(returns, rolling_vol, ticker, window=30)
    plot_drawdown(drawdown_series, ticker)
    
    # Display all plots
    plt.show()
    
    print("Analysis complete! All plots have been displayed.")
    print("\nNote: Close the plot windows to exit the program.")


# Entry point of the program
if __name__ == "__main__":
    main()

