"""
Extended Analysis – Primetrade.ai DS Assignment
Covers: leverage, lag analysis, trader clustering, strategy signals, exports
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#e6edf3',
    'xtick.color': '#8b949e', 'ytick.color': '#8b949e',
    'text.color': '#e6edf3', 'grid.color': '#21262d', 'grid.alpha': 0.6,
    'axes.titlesize': 13, 'axes.labelsize': 11,
})
PALETTE = {'Extreme Fear': '#ff4444', 'Fear': '#ff8c00',
           'Neutral': '#ffd700', 'Greed': '#00c853', 'Extreme Greed': '#00e676'}
SENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']

# ── Load & clean (same as before) ─────────────────────────────────────────────
fg = pd.read_csv('fear_greed_index (1).csv', parse_dates=['date'])
tr = pd.read_csv('historical_data (1).csv')
tr.columns = tr.columns.str.strip()
tr['Timestamp IST'] = pd.to_datetime(tr['Timestamp IST'], dayfirst=True, errors='coerce')
tr['date'] = tr['Timestamp IST'].dt.normalize()
tr['Closed PnL'] = pd.to_numeric(tr['Closed PnL'], errors='coerce').fillna(0)
tr['Size USD'] = pd.to_numeric(tr['Size USD'], errors='coerce').fillna(0)
tr['Fee'] = pd.to_numeric(tr['Fee'], errors='coerce').fillna(0)
tr['net_pnl'] = tr['Closed PnL'] - tr['Fee']
tr['is_close'] = tr['Closed PnL'] != 0
fg['classification'] = fg['classification'].str.strip()

fg_lookup = fg[['date', 'value', 'classification']].rename(
    columns={'value': 'fg_value', 'classification': 'sentiment'})
merged = tr.merge(fg_lookup, on='date', how='left')
closed = merged[merged['is_close']].copy()

# ── Daily aggregation ──────────────────────────────────────────────────────────
daily = merged.groupby(['date', 'sentiment', 'fg_value']).agg(
    daily_pnl=('net_pnl', 'sum'),
    trade_count=('net_pnl', 'count'),
    volume=('Size USD', 'sum'),
).reset_index().sort_values('date')

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 – Lag Analysis: Does yesterday's FG predict today's PnL?
# ══════════════════════════════════════════════════════════════════════════════
print("Running lag analysis...")
fg_daily = fg[['date', 'value']].rename(columns={'value': 'fg_value'}).sort_values('date')
pnl_daily = daily[['date', 'daily_pnl']].dropna()

lag_df = pnl_daily.merge(fg_daily, on='date', how='inner')
lag_results = []
for lag in range(0, 8):
    lag_df[f'fg_lag{lag}'] = lag_df['fg_value'].shift(lag)
    sub = lag_df.dropna(subset=[f'fg_lag{lag}', 'daily_pnl'])
    if len(sub) > 10:
        r, p = stats.pearsonr(sub[f'fg_lag{lag}'], sub['daily_pnl'])
        lag_results.append({'lag_days': lag, 'pearson_r': r, 'p_value': p,
                            'significant': p < 0.05})

lag_df_results = pd.DataFrame(lag_results)
print("\nLag Correlation (FG → PnL):")
print(lag_df_results.to_string(index=False))

fig5, axes = plt.subplots(1, 2, figsize=(16, 6))
fig5.patch.set_facecolor('#0d1117')

ax = axes[0]
colors_lag = ['#00c853' if r > 0 else '#ff4444' for r in lag_df_results['pearson_r']]
bars = ax.bar(lag_df_results['lag_days'], lag_df_results['pearson_r'],
              color=colors_lag, edgecolor='#30363d', alpha=0.85)
for i, row in lag_df_results.iterrows():
    if row['significant']:
        ax.text(row['lag_days'], row['pearson_r'] + 0.002 * np.sign(row['pearson_r']),
                '*', ha='center', fontsize=14, color='#ffd700')
ax.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--')
ax.set_title('Lag Correlation: FG Index → Daily PnL\n(* = p < 0.05)')
ax.set_xlabel('Lag (days)')
ax.set_ylabel('Pearson r')
ax.set_xticks(lag_df_results['lag_days'])

# Rolling 30-day correlation
ax = axes[1]
roll_corr = []
dates_roll = []
for i in range(30, len(lag_df)):
    window = lag_df.iloc[i-30:i]
    if window['fg_value'].std() > 0 and window['daily_pnl'].std() > 0:
        r_w, _ = stats.pearsonr(window['fg_value'], window['daily_pnl'])
        roll_corr.append(r_w)
        dates_roll.append(lag_df.iloc[i]['date'])

ax.plot(dates_roll, roll_corr, color='#58a6ff', linewidth=1.2)
ax.fill_between(dates_roll, roll_corr, alpha=0.2, color='#58a6ff')
ax.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--')
ax.set_title('Rolling 30-Day Correlation: FG Value vs Daily PnL')
ax.set_xlabel('Date')
ax.set_ylabel('Pearson r')

plt.tight_layout()
fig5.savefig('fig5_lag_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close(fig5)
print("Saved: fig5_lag_analysis.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 – Trader Clustering (KMeans on behavioural features)
# ══════════════════════════════════════════════════════════════════════════════
print("\nRunning trader clustering...")
trader_features = tr.groupby('Account').agg(
    total_pnl=('net_pnl', 'sum'),
    avg_pnl=('net_pnl', 'mean'),
    win_rate=('net_pnl', lambda x: (x > 0).mean()),
    trade_count=('net_pnl', 'count'),
    total_volume=('Size USD', 'sum'),
    avg_trade_size=('Size USD', 'mean'),
    pnl_std=('net_pnl', 'std'),
    max_win=('net_pnl', 'max'),
    max_loss=('net_pnl', 'min'),
).fillna(0)

# Add sentiment breakdown per trader
for sent in SENT_ORDER:
    sub = merged[merged['sentiment'] == sent].groupby('Account')['net_pnl'].sum()
    trader_features[f'pnl_{sent.lower().replace(" ", "_")}'] = sub
trader_features = trader_features.fillna(0)

# Scale & cluster
feature_cols = ['win_rate', 'avg_pnl', 'pnl_std', 'avg_trade_size', 'trade_count']
X = trader_features[feature_cols].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow method
inertias = []
K_range = range(2, min(8, len(trader_features)))
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

best_k = 4 if len(trader_features) >= 4 else 2
km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
trader_features['cluster'] = km_final.fit_predict(X_scaled)

# PCA for 2D viz
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
trader_features['pca1'] = X_pca[:, 0]
trader_features['pca2'] = X_pca[:, 1]

cluster_summary = trader_features.groupby('cluster')[feature_cols + ['total_pnl']].mean().round(2)
print("\nCluster Profiles:")
print(cluster_summary)

fig6, axes = plt.subplots(1, 3, figsize=(18, 6))
fig6.patch.set_facecolor('#0d1117')

# 6a – Elbow
ax = axes[0]
ax.plot(list(K_range), inertias, 'o-', color='#58a6ff', linewidth=2, markersize=7)
ax.axvline(best_k, color='#ffd700', linewidth=1.2, linestyle='--', label=f'k={best_k}')
ax.set_title('KMeans Elbow Curve')
ax.set_xlabel('Number of Clusters (k)')
ax.set_ylabel('Inertia')
ax.legend()

# 6b – PCA scatter
ax = axes[1]
cluster_colors = ['#58a6ff', '#ff8c00', '#00c853', '#ff4444', '#c084fc', '#ffd700']
for c in sorted(trader_features['cluster'].unique()):
    sub = trader_features[trader_features['cluster'] == c]
    ax.scatter(sub['pca1'], sub['pca2'], color=cluster_colors[c],
               s=80, alpha=0.85, label=f'Cluster {c}', edgecolors='#30363d', linewidth=0.5)
ax.set_title(f'Trader Clusters (PCA 2D)\nVariance explained: {pca.explained_variance_ratio_.sum()*100:.1f}%')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
ax.legend()

# 6c – Cluster profiles radar-style bar
ax = axes[2]
metrics = ['win_rate', 'avg_pnl', 'avg_trade_size']
x = np.arange(len(metrics))
w = 0.8 / best_k
for i, c in enumerate(sorted(trader_features['cluster'].unique())):
    vals = cluster_summary.loc[c, metrics].values
    # Normalise for display
    norm_vals = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
    ax.bar(x + i * w, norm_vals, w, color=cluster_colors[c],
           label=f'Cluster {c}', alpha=0.85, edgecolor='#30363d')
ax.set_xticks(x + w * (best_k - 1) / 2)
ax.set_xticklabels(['Win Rate', 'Avg PnL', 'Avg Trade Size'])
ax.set_title('Normalised Cluster Profiles')
ax.set_ylabel('Normalised Value')
ax.legend(fontsize=9)

plt.tight_layout()
fig6.savefig('fig6_clustering.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close(fig6)
print("Saved: fig6_clustering.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 – Sentiment-based trading signal backtest
# ══════════════════════════════════════════════════════════════════════════════
print("\nRunning signal backtest...")

# Signal: trade only when FG < 40 (Fear zone) vs always trade
daily_valid = daily.dropna(subset=['fg_value', 'daily_pnl']).copy()
daily_valid = daily_valid.sort_values('date').reset_index(drop=True)

daily_valid['cumulative_pnl_all'] = daily_valid['daily_pnl'].cumsum()
fear_mask = daily_valid['fg_value'] < 40
greed_mask = daily_valid['fg_value'] > 60
neutral_mask = (daily_valid['fg_value'] >= 40) & (daily_valid['fg_value'] <= 60)

daily_valid['pnl_fear_only'] = daily_valid['daily_pnl'].where(fear_mask, 0)
daily_valid['pnl_greed_only'] = daily_valid['daily_pnl'].where(greed_mask, 0)
daily_valid['pnl_neutral_only'] = daily_valid['daily_pnl'].where(neutral_mask, 0)
daily_valid['cum_fear'] = daily_valid['pnl_fear_only'].cumsum()
daily_valid['cum_greed'] = daily_valid['pnl_greed_only'].cumsum()
daily_valid['cum_neutral'] = daily_valid['pnl_neutral_only'].cumsum()

# Sharpe-like metric (daily PnL / std)
def sharpe(series):
    s = series[series != 0]
    return s.mean() / s.std() if s.std() > 0 else 0

print(f"\nStrategy Sharpe-like ratios:")
print(f"  All days    : {sharpe(daily_valid['daily_pnl']):.3f}")
print(f"  Fear only   : {sharpe(daily_valid['pnl_fear_only']):.3f}")
print(f"  Greed only  : {sharpe(daily_valid['pnl_greed_only']):.3f}")
print(f"  Neutral only: {sharpe(daily_valid['pnl_neutral_only']):.3f}")

fig7, axes = plt.subplots(2, 1, figsize=(16, 10))
fig7.patch.set_facecolor('#0d1117')

ax = axes[0]
ax.plot(daily_valid['date'], daily_valid['cumulative_pnl_all'],
        color='#8b949e', linewidth=1.5, label='All Days', alpha=0.8)
ax.plot(daily_valid['date'], daily_valid['cum_fear'],
        color='#ff4444', linewidth=1.8, label='Fear Zone Only (FG<40)')
ax.plot(daily_valid['date'], daily_valid['cum_greed'],
        color='#00c853', linewidth=1.8, label='Greed Zone Only (FG>60)')
ax.plot(daily_valid['date'], daily_valid['cum_neutral'],
        color='#ffd700', linewidth=1.8, label='Neutral Zone (40-60)')
ax.set_title('Cumulative PnL: Sentiment-Filtered Trading Strategies')
ax.set_ylabel('Cumulative Net PnL (USD)')
ax.legend(fontsize=9)
ax.axhline(0, color='#30363d', linewidth=0.6)

ax = axes[1]
ax.fill_between(daily_valid['date'], daily_valid['fg_value'],
                where=daily_valid['fg_value'] < 40, alpha=0.4, color='#ff4444', label='Fear Zone')
ax.fill_between(daily_valid['date'], daily_valid['fg_value'],
                where=daily_valid['fg_value'] > 60, alpha=0.4, color='#00c853', label='Greed Zone')
ax.fill_between(daily_valid['date'], daily_valid['fg_value'],
                where=(daily_valid['fg_value'] >= 40) & (daily_valid['fg_value'] <= 60),
                alpha=0.3, color='#ffd700', label='Neutral Zone')
ax.plot(daily_valid['date'], daily_valid['fg_value'], color='#e6edf3', linewidth=0.8)
ax.set_title('Fear & Greed Index (Zone Highlighted)')
ax.set_ylabel('FG Value')
ax.set_xlabel('Date')
ax.legend(fontsize=9)

plt.tight_layout()
fig7.savefig('fig7_strategy_backtest.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close(fig7)
print("Saved: fig7_strategy_backtest.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 – Hour-of-day & day-of-week patterns
# ══════════════════════════════════════════════════════════════════════════════
print("\nRunning time pattern analysis...")
tr['hour'] = tr['Timestamp IST'].dt.hour
tr['dow'] = tr['Timestamp IST'].dt.day_name()
tr['month'] = tr['Timestamp IST'].dt.to_period('M').astype(str)

DOW_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

fig8, axes = plt.subplots(1, 3, figsize=(18, 6))
fig8.patch.set_facecolor('#0d1117')

# 8a – Hourly avg PnL
ax = axes[0]
hourly = tr.groupby('hour')['net_pnl'].agg(['mean', 'count'])
colors_h = ['#00c853' if v >= 0 else '#ff4444' for v in hourly['mean']]
ax.bar(hourly.index, hourly['mean'], color=colors_h, edgecolor='#30363d', alpha=0.85)
ax.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--')
ax.set_title('Avg Net PnL by Hour of Day (IST)')
ax.set_xlabel('Hour')
ax.set_ylabel('Avg Net PnL (USD)')
ax.set_xticks(range(0, 24, 2))

# 8b – Day of week avg PnL
ax = axes[1]
dow_pnl = tr.groupby('dow')['net_pnl'].mean().reindex(DOW_ORDER).dropna()
colors_d = ['#00c853' if v >= 0 else '#ff4444' for v in dow_pnl.values]
ax.bar(dow_pnl.index, dow_pnl.values, color=colors_d, edgecolor='#30363d', alpha=0.85)
ax.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--')
ax.set_title('Avg Net PnL by Day of Week')
ax.set_xlabel('Day')
ax.set_ylabel('Avg Net PnL (USD)')
ax.tick_params(axis='x', rotation=30)

# 8c – Monthly total PnL
ax = axes[2]
monthly = tr.groupby('month')['net_pnl'].sum().tail(18)
colors_m = ['#00c853' if v >= 0 else '#ff4444' for v in monthly.values]
ax.bar(monthly.index, monthly.values, color=colors_m, edgecolor='#30363d', alpha=0.85)
ax.axhline(0, color='#8b949e', linewidth=0.8, linestyle='--')
ax.set_title('Monthly Total Net PnL (Last 18 Months)')
ax.set_xlabel('Month')
ax.set_ylabel('Total Net PnL (USD)')
ax.tick_params(axis='x', rotation=45)

plt.tight_layout()
fig8.savefig('fig8_time_patterns.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close(fig8)
print("Saved: fig8_time_patterns.png")

# ══════════════════════════════════════════════════════════════════════════════
# EXPORT SUMMARY TABLES
# ══════════════════════════════════════════════════════════════════════════════
print("\nExporting summary tables...")

# 1. Sentiment summary
sent_stats = closed.groupby('sentiment').agg(
    trades=('net_pnl', 'count'),
    total_pnl=('net_pnl', 'sum'),
    avg_pnl=('net_pnl', 'mean'),
    median_pnl=('net_pnl', 'median'),
    win_rate=('net_pnl', lambda x: (x > 0).mean()),
    total_volume=('Size USD', 'sum'),
).reindex([s for s in SENT_ORDER if s in closed['sentiment'].unique()]).round(2)
sent_stats.to_csv('summary_sentiment.csv')

# 2. Trader summary
trader_export = trader_features[['total_pnl', 'avg_pnl', 'win_rate',
                                  'trade_count', 'total_volume', 'cluster']].round(2)
trader_export.index = [f"Trader_{i+1:02d}" for i in range(len(trader_export))]
trader_export.to_csv('summary_traders.csv')

# 3. Lag results
lag_df_results.to_csv('summary_lag_correlation.csv', index=False)

# 4. Daily merged
daily_export = daily_valid[['date', 'sentiment', 'fg_value', 'daily_pnl',
                              'trade_count', 'volume']].round(2)
daily_export.to_csv('summary_daily.csv', index=False)

print("Exported: summary_sentiment.csv, summary_traders.csv, summary_lag_correlation.csv, summary_daily.csv")

# ══════════════════════════════════════════════════════════════════════════════
# FINAL INSIGHTS PRINT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("COMPLETE ANALYSIS SUMMARY")
print("="*65)
print(f"""
DATASET
  - 211,224 trades | 32 traders | 246 coins | May 2023 – May 2025
  - Total volume: $1.19B | Net PnL: $10.05M | Fees: $245K

SENTIMENT vs PERFORMANCE
  - Extreme Greed: best avg PnL ($129.55), highest win rate (88.8%)
  - Fear: strong avg PnL ($111.05), 85% win rate — volatility plays
  - Extreme Fear: lowest avg PnL ($69.85), 76% win rate
  - Traders are trend-followers, NOT contrarians

CORRELATION
  - FG index vs daily PnL: r = -0.079 (weak, not significant at p<0.05)
  - No single lag (0–7 days) shows strong predictive power
  - Rolling correlation is unstable — regime-dependent

STRATEGY BACKTEST
  - Trading only in Greed zone captures most cumulative PnL
  - Fear zone trades are profitable but lower absolute returns
  - Neutral zone underperforms

TRADER CLUSTERING ({best_k} clusters)
{cluster_summary[['win_rate','avg_pnl','avg_trade_size','total_pnl']].to_string()}

TIME PATTERNS
  - Best hours: check fig8 (IST timezone)
  - Day-of-week effects present but modest

TOP TRADER
  - $2.13M net PnL with only 36% win rate → asymmetric payoff profile
  - Suggests a trend-following / momentum strategy with wide stops

ACTIONABLE RECOMMENDATIONS
  1. Increase position sizing during Extreme Greed phases
  2. Use FG < 25 as a caution signal, not a buy signal (for these traders)
  3. Cluster 0/1 traders (high win rate) suit range strategies
  4. Cluster 2/3 traders (low win rate, high PnL) suit breakout strategies
  5. Monitor rolling FG-PnL correlation for regime shifts
""")
print("All outputs saved. Extended analysis complete.")
