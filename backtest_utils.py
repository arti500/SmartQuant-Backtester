import numpy as np
import pandas as pd

def compute_cagr(equity, periods_per_year=252):
    """
    equity : pd.Series indexed by datetime of cumulative equity (portfolio value)
    returns CAGR as float
    """
    start_val = equity.iloc[0]
    end_val = equity.iloc[-1]
    n_days = (equity.index[-1] - equity.index[0]).days
    years = n_days / 365.25
    if years <= 0:
        return np.nan
    cagr = (end_val / start_val) ** (1 / years) - 1
    return cagr

def compute_annual_volatility(returns, periods_per_year=252):
    """
    returns : pd.Series of daily returns (decimal)
    """
    return returns.std() * np.sqrt(periods_per_year)

def compute_sharpe(returns, risk_free_rate=0.0, periods_per_year=252):
    """
    returns: pd.Series of periodic returns (daily)
    risk_free_rate: annual risk-free rate (decimal)
    """
    # convert annual rf to periodic
    if returns.empty:
        return np.nan
    rf_period = (1 + risk_free_rate) ** (1/periods_per_year) - 1
    excess = returns - rf_period
    if returns.std() == 0:
        return np.nan
    sharpe = (excess.mean() / returns.std()) * np.sqrt(periods_per_year)
    return sharpe

def max_drawdown(equity_series):
    """
    equity_series: pd.Series of portfolio value
    returns (max_drawdown_decimal, drawdown_series)
    """
    roll_max = equity_series.cummax()
    drawdown = (equity_series - roll_max) / roll_max
    max_dd = drawdown.min()  # negative number
    return max_dd, drawdown

def summary_stats(equity_series, returns_series, risk_free_rate=0.0):
    cagr = compute_cagr(equity_series)
    ann_vol = compute_annual_volatility(returns_series)
    sharpe = compute_sharpe(returns_series, risk_free_rate)
    max_dd, _ = max_drawdown(equity_series)
    total_return = equity_series.iloc[-1] / equity_series.iloc[0] - 1
    return dict(
        total_return=total_return,
        cagr=cagr,
        annual_volatility=ann_vol,
        sharpe=sharpe,
        max_drawdown=max_dd
    )
