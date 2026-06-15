import pandas as pd
import yfinance as yf
import numpy as np


def fetch_stock_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Downloads authentic historic daily asset bars via Yahoo Finance."""
    print(f"Ingesting historical market records for {ticker}...")
    df = yf.download(ticker, start=start_date, end=end_date)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    df.columns = [col.lower() for col in df.columns]
    return df


def generate_mock_news_data(
    ticker: str, start_date: str, end_date: str
) -> pd.DataFrame:
    """
    Simulates a production-grade external headline dataset.
    Emits sparse, realistic text news events on only 15% of business days
    to accurately reflect real-world alternative data distribution channels.
    """
    print("Loading timestamped alternative text events...")
    date_range = pd.date_range(start=start_date, end=end_date, freq="B")

    historical_headlines = [
        f"Earnings preview: What to expect from {ticker} regulatory filing",
        f"Tech sector fluctuations impact active volume in {ticker} trading",
        f"Options market sentiment shifts for {ticker} ahead of product keynote",
        f"Global supply patterns create mixed outlook for major makers like {ticker}",
        f"Patent applications reveal long-term R&D investment choices at {ticker}",
    ]

    # Establish a sparse distribution matrix (News doesn't drop every single hour)
    np.random.seed(101)
    news_records = []

    for current_date in date_range:
        # 15% chance a news headline drops on any given trading day
        if np.random.rand() < 0.15:
            news_records.append(
                {
                    "date": current_date,
                    "headline": np.random.choice(historical_headlines),
                }
            )

    if not news_records:  # Fallback to prevent empty frame errors
        news_records.append(
            {"date": date_range[0], "headline": f"Initial market report for {ticker}"}
        )

    return pd.DataFrame(news_records)
