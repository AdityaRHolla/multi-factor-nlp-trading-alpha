import os
import pandas as pd
from src.data_loader import fetch_stock_data, generate_mock_news_data
from src.model import initialize_sentiment_analyzer, calculate_sentiment_scores
from src.train import run_backtest


def main():
    # Parameters
    ticker = "AAPL"
    start_date = "2024-01-01"
    end_date = "2024-12-31"

    # 1. Fetch Price and Text Data
    price_df = fetch_stock_data(ticker, start_date, end_date)
    raw_news_df = generate_mock_news_data(ticker, start_date, end_date)

    price_df.to_csv("data/raw/prices.csv", index=False)
    raw_news_df.to_csv("data/raw/news.csv", index=False)

    # 2. Extract Text Features via Hugging Face Pipeline
    nlp_pipeline = initialize_sentiment_analyzer()
    scored_news_df = calculate_sentiment_scores(raw_news_df, nlp_pipeline)

    # 3. Merge DataFrames on Common Datetime Vector
    price_df["date"] = pd.to_datetime(price_df["date"])
    scored_news_df["date"] = pd.to_datetime(scored_news_df["date"])

    merged_df = pd.merge(price_df, scored_news_df, on="date", how="left")
    merged_df["sentiment_score"] = merged_df["sentiment_score"].fillna(0.0)

    # Cache processed tables to prevent expensive re-computes later
    merged_df.to_csv("data/processed/portfolio_inputs.csv", index=False)
    print("Processed feature matrices saved to data/processed/")

    # 4. Trigger Backtest and Extract Performance Analytics
    cerebro_engine = run_backtest(merged_df)

    # (Optional) Uncomment below line to plot engine charts locally
    cerebro_engine.plot(style='candlestick')


if __name__ == "__main__":
    main()
