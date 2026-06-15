# Multi-Factor Sentiment & Momentum Algorithmic Trading Framework

An institutional-grade quantitative trading architecture that generates multi-factor alpha models by combining transformer-based NLP alternative data with technical market filters. The system leverages FinBERT for textual sentiment classification, utilizes Relative Strength Index (RSI) metrics as a structural risk gate, and implements dynamic inventory skewing to scale portfolio asset allocations. Backtested across historical asset records via an event-driven engine, the strategy optimizes risk-adjusted returns while insulating capital against volatility regimes and execution friction.

---

## 📈 Strategy Performance Metrics

The framework was backtested across historical equity data with a **0.1% commission fee drag** per trade to simulate realistic execution friction:

*   **Final Portfolio Value**: \$107,887.38 (From a \$100,000 baseline)
*   **Sharpe Ratio**: **1.3172**
*   **Maximum Drawdown**: **2.73%**
*   **Total Logged Trades**: 10

---

## 🧠 System Architecture & Implementation

### 1. Alternative Data Ingestion & Pipeline
*   **Market Feeds**: Automated extraction of historical daily asset bars (OHLCV) via the `yfinance` API.
*   **Sparse Text Stream**: Standardizes and processes real timestamped human text records from the Kaggle Financial News dataset, mapping news events to sparse publication dates to avoid high-density noise traps.

### 2. Transformer-Based Feature Engineering
*   Pipes unstructured text data through a pre-trained **FinBERT neural network** using Hugging Face pipelines.
*   Converts daily text sentiment frames directly into clean, daily numeric alpha signal vectors ranging from `-1` (bearish) to `+1` (bullish).

### 3. Multi-Factor Risk Gating
*   Integrates a traditional technical momentum indicator (**14-Day RSI**) to act as a defensive barrier.
*   Prevents "chasing market peaks" by establishing an entry gate: trades are initialized only when yesterday's sentiment is high (`>= 0.2`) and the asset is not overbought (`RSI < 70`).

### 4. Dynamic Inventory Skewing
*   Replaces naive static sizers with an institutional asset-allocation algorithm.
*   Calculates real-time position sizes dynamically based on a joint matrix: **Signal Strength × Technical Risk**, capping single-trade capital exposure near 30% to maximize dry-powder cash reserves.

---

## 📁 Project Directory Structure

```text
sent_alpha/
├── data/
│   ├── raw/            # Raw market data and Kaggle news.csv files
│   └── processed/      # Combined time-series data with FinBERT features
├── src/
│   ├── __init__.py
│   ├── data_loader.py  # Data extraction and parsing utilities
│   ├── model.py        # FinBERT NLP sentiment classification engine
│   └── train.py        # Event-driven backtesting loop and strategy logic
├── .gitignore          # Prevents tracking large data caches and venv
├── main.py             # Main pipeline orchestration script
├── README.md           # Production documentation
└── requirements.txt    # Project dependencies
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository and install dependencies inside a virtual environment:
```bash
python -m venv venv
source venv/Scripts/activate  # On Mac/Linux: source venv/bin/activate
pip install --upgrade pip setuptools
pip install -r requirements.txt
```

### 2. Ingest News Data
1. Download the historical news database from Kaggle.
2. Extract the file to your project root as `data/raw/news.csv`.

### 3. Execute the Pipeline
Run the main orchestration script to run data parsing, model inference, and event-driven backtesting in a single shot:
```bash
python main.py
```
