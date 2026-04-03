# Primetrade.ai – Data Science Assignment
### Bitcoin Fear & Greed Index vs Hyperliquid Trader Performance

---

## Overview

This project explores the relationship between Bitcoin market sentiment (Fear & Greed Index) and real trader performance data from Hyperliquid. The goal is to uncover hidden patterns and deliver actionable insights for smarter trading strategies.

---

## Datasets

| File | Description |
|---|---|
| `fear_greed_index (1).csv` | Daily Bitcoin Fear & Greed Index (2018–2025). Columns: `timestamp`, `value`, `classification`, `date` |
| `historical_data (1).csv` | 211,224 trades from 32 Hyperliquid accounts (May 2023–May 2025). Columns: `Account`, `Coin`, `Execution Price`, `Size USD`, `Side`, `Timestamp IST`, `Closed PnL`, `Fee`, etc. |

---

## Project Structure

```
├── analysis_extended.py          # Main analysis script (run this)
├── fear_greed_index (1).csv      # Dataset 1 – Sentiment
├── historical_data (1).csv       # Dataset 2 – Trader data
│
├── fig1_overview.png             # Sentiment distribution, avg PnL, win rate, volume
├── fig2_timeseries.png           # FG index timeline, daily PnL, violin distributions
├── fig3_traders.png              # Top traders, coin PnL, BUY vs SELL by sentiment
├── fig4_heatmap_contrarian.png   # Sentiment × coin heatmap, profitable days %
├── fig5_lag_analysis.png         # Lag correlation (0–7 days), rolling 30-day correlation
├── fig6_clustering.png           # KMeans trader clustering, PCA 2D, cluster profiles
├── fig7_strategy_backtest.png    # Cumulative PnL by sentiment zone strategy
├── fig8_time_patterns.png        # Hourly, day-of-week, monthly PnL patterns
│
├── summary_sentiment.csv         # PnL, win rate, volume aggregated by sentiment
├── summary_traders.csv           # Per-trader stats + cluster label
├── summary_lag_correlation.csv   # Pearson r for each lag (0–7 days)
└── summary_daily.csv             # Daily merged data (sentiment + PnL + volume)
```

---

## How to Run

**Requirements**
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

**Run**
```bash
python analysis_extended.py
```

Generates all 8 charts and 4 CSV exports automatically.

---

## Analysis Breakdown

### 1. Sentiment vs Performance
Trades merged with daily FG sentiment label. Aggregated by sentiment:

| Sentiment | Trades | Avg PnL/Trade | Win Rate | Total Volume |
|---|---|---|---|---|
| Extreme Fear | 10,406 | $69.85 | 76% | $56.9M |
| Fear | 29,808 | $111.05 | 85% | $239.7M |
| Neutral | 18,159 | $69.97 | 82% | $100.9M |
| Greed | 25,176 | $84.23 | 76% | $136.9M |
| Extreme Greed | 20,853 | $129.55 | 89% | $57.9M |

### 2. Correlation & Lag Analysis
- FG index vs same-day PnL: **r = -0.079** (not significant, p = 0.086)
- **Lag-1 is the only statistically significant predictor** (r = -0.103, p = 0.024)
- Rolling 30-day correlation is regime-dependent — no stable linear relationship

### 3. Strategy Backtest (Sentiment Zones)
Simulated trading only within specific FG zones:

| Strategy | Sharpe-like Ratio |
|---|---|
| All days | 0.294 |
| Fear only (FG < 40) | 0.365 |
| Greed only (FG > 60) | 0.222 |
| Neutral only (FG 40–60) | **0.432** |

Neutral zone delivers the best risk-adjusted returns despite lower absolute PnL.

### 4. Trader Clustering (KMeans, k=4)
4 distinct trader archetypes identified via behavioural features (win rate, avg PnL, trade size, frequency):

| Cluster | Win Rate | Avg PnL | Avg Trade Size | Profile |
|---|---|---|---|---|
| 0 | 45% | $38 | $2,014 | High-frequency scalpers |
| 1 | 39% | $53 | $4,180 | Swing traders |
| 2 | 39% | $32 | $24,666 | Whale / large-size traders |
| 3 | 35% | $365 | $6,619 | Momentum / breakout traders |

### 5. Time Patterns
- Hourly, day-of-week, and monthly PnL patterns analysed (IST timezone)
- Monthly trends show clear bull/bear regime shifts

---

## Key Insights

1. **Traders are trend-followers, not contrarians** — performance peaks during Extreme Greed, not Fear
2. **Lag-1 FG signal** — yesterday's FG index has a weak but statistically significant negative correlation with today's PnL
3. **Top trader made $2.13M with only 36% win rate** — pure asymmetric payoff (let winners run, cut losers fast)
4. **Neutral zone is most consistent** — best Sharpe-like ratio (0.432) across all sentiment zones
5. **Fear periods still profitable** — 85% win rate during Fear suggests skilled volatility exploitation

## Actionable Recommendations

1. Increase position sizing during Extreme Greed phases for trend-following strategies
2. Use FG < 25 (Extreme Fear) as a caution signal — lower avg PnL and win rate
3. Monitor Lag-1 FG as a lightweight daily signal input
4. Cluster 0/1 traders (higher win rate) are suited to range/mean-reversion strategies
5. Cluster 3 traders (low win rate, high avg PnL) are suited to breakout/momentum strategies
6. Track rolling 30-day FG-PnL correlation to detect regime shifts early

---

## Tech Stack

- Python 3.13
- pandas, numpy, scipy
- matplotlib, seaborn
- scikit-learn (KMeans, PCA, StandardScaler)
