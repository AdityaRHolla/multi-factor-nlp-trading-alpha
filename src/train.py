import pandas as pd
import backtrader as bt


class SentimentStrategy(bt.Strategy):
    """
    Multi-Factor Alpha Execution Loop.
    Combines NLP text features with technical boundaries via backtrader indicators.
    """

    params = (
        ("buy_threshold", 0.2),
        ("sell_threshold", -0.2),
    )

    def __init__(self):
        self.dataclose = self.datas[0].close
        self.sentiment = self.datas[0].sentiment_score
        self.rsi = bt.indicators.RelativeStrengthIndex(period=14)

    def next(self):
        # Prevent look-ahead bias by checking yesterday's final data point
        current_sentiment = self.sentiment[-1]

        # If no headline dropped yesterday, hold current allocations
        if current_sentiment == 0.0:
            return

        if current_sentiment >= self.params.buy_threshold and self.rsi[-1] < 70:
            # Allocate 40% target weight when conditions are optimal
            self.order_target_percent(target=0.40)
        elif current_sentiment <= self.params.sell_threshold or self.rsi[-1] > 80:
            # Draw down allocations during high technical risk zones
            self.order_target_percent(target=0.0)


class SentimentDataFeed(bt.feeds.PandasData):
    """Parses structural pricing data along with custom text columns."""

    lines = ("sentiment_score",)
    params = (
        ("datetime", "date"),
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("sentiment_score", "sentiment_score"),
        ("openinterest", -1),
    )


def run_backtest(merged_df: pd.DataFrame, initial_cash=100000.0):
    cerebro = bt.Cerebro()
    cerebro.addstrategy(SentimentStrategy)

    merged_df["date"] = pd.to_datetime(merged_df["date"])
    data_feed = SentimentDataFeed(dataname=merged_df)
    cerebro.adddata(data_feed)

    cerebro.broker.setcash(initial_cash)
    cerebro.broker.setcommission(commission=0.001)  # Add real commission fee drag

    cerebro.addanalyzer(
        bt.analyzers.SharpeRatio,
        _name="sharpe",
        timeframe=bt.TimeFrame.Days,
        annualize=True,
    )
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Transactions, _name="tx")

    print(f"Starting Portfolio Value: {initial_cash:.2f}")
    results = cerebro.run()
    strat = results[0]

    final_value = cerebro.broker.getvalue()
    print(f"Final Portfolio Value: {final_value:.2f}")

    sharpe = strat.analyzers.sharpe.get_analysis().get("sharperatio", 0.0)
    max_dd = strat.analyzers.drawdown.get_analysis().get("max", {}).get("drawdown", 0.0)
    tx_log = strat.analyzers.tx.get_analysis()

    print("\n--- Performance Metrics ---")
    print(f"Sharpe Ratio: {sharpe if sharpe is not None else 0.0:.4f}")
    print(f"Max Drawdown: {max_dd:.2f}%")
    print(f"Total Logged Trades: {len(tx_log)}")

    return cerebro
