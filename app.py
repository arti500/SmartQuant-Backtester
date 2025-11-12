import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from backtesting import Backtest
from strategies import MACrossStrategy, macross_signals
from backtest_utils import summary_stats, max_drawdown

st.set_page_config(layout="wide", page_title="SmartQuant Backtester")
st.title("🔁 SmartQuant Backtester")
st.write("Backtest trading strategies, view equity curve and key metrics (CAGR, Sharpe, Max Drawdown).")

# Sidebar - inputs
st.sidebar.header("Backtest Inputs")
ticker = st.sidebar.text_input("Ticker", value="AAPL")
start_date = st.sidebar.date_input("Start date", datetime(2018,1,1))
end_date = st.sidebar.date_input("End date", datetime.today())
fast_ma = st.sidebar.number_input("Fast MA", min_value=2, max_value=200, value=20)
slow_ma = st.sidebar.number_input("Slow MA", min_value=2, max_value=400, value=50)
initial_capital = st.sidebar.number_input("Initial capital (₹)", min_value=1000, value=100000)

st.sidebar.markdown("---")
st.sidebar.write("Strategy")
strategy_choice = st.sidebar.selectbox("Strategy", ["MA Crossover"])
run_bt = st.sidebar.button("Run Backtest")

@st.cache_data(ttl=60*60)
def get_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end)
    if df.empty:
        return df
    df = df[['Open','High','Low','Close','Volume']].copy()
    df.index = pd.to_datetime(df.index)
    return df

df = get_data(ticker, start_date, end_date)
if df.empty:
    st.error("No data found — try another ticker or check dates.")
    st.stop()

st.subheader(f"Data preview: {ticker}")
st.dataframe(df.tail())

# Run backtest when button pressed
if run_bt:
    st.info("Running backtest... this may take a second.")
    if strategy_choice == "MA Crossover":
        # Use Backtesting.py
        bt = Backtest(df, MACrossStrategy, cash=initial_capital, commission=0.0,
                      exclusive_orders=True)
        stats = bt.run(fast=fast_ma, slow=slow_ma)
        # stats is a pandas Series-like object
        # Get equity curve
        res = bt._equity_curve  # DataFrame with 'Equity' and 'Return' etc.
        eq = res['Equity']
        returns = res['Return']  # periodic returns (pct)
        # compute additional metrics using summary_stats
        summary = summary_stats(eq, returns)
        max_dd, dd_series = max_drawdown(eq)

        # Display summary metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Return", f"{summary['total_return']*100:.2f}%")
        col2.metric("CAGR", f"{summary['cagr']*100:.2f}%")
        col3.metric("Sharpe (ann)", f"{summary['sharpe']:.2f}")
        col4.metric("Max Drawdown", f"{summary['max_drawdown']*100:.2f}%")

        st.subheader("Equity Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq.index, y=eq.values, mode='lines', name='Equity'))
        fig.update_layout(title="Equity Curve", xaxis_title="Date", yaxis_title="Portfolio Value")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Drawdown (most negative = max drawdown)")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=dd_series.index, y=dd_series.values, mode='lines', name='Drawdown'))
        fig2.update_layout(title="Drawdown", xaxis_title="Date", yaxis_title="Drawdown (decimal)")
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Backtest Statistics (from backtesting lib)")
        st.write(stats)

        # Show trades table (if available)
        st.subheader("Trades")
        trades = bt.trades
        if len(trades) > 0:
            trades_df = pd.DataFrame([t._asdict() for t in trades])
            # Keep relevant columns (Time-in, Entry, Exit, Size, PnL)
            st.dataframe(trades_df[['EntryTime','ExitTime','EntryPrice','ExitPrice','Size','PnL']].tail(20))
        else:
            st.write("No trades executed for this parameter set.")

        st.success("Backtest complete.")

    else:
        st.warning("Selected strategy not implemented yet.")
