"""Price and volume features for every stock.

Input for each stock is a daily OHLCV DataFrame with columns
Open, High, Low, Close, Volume and a DatetimeIndex. All features use only data
up to and including that day, so they can be used for honest backtests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "ret_5d", "ret_20d", "ret_60d", "ret_120d",
    "px_vs_sma20", "px_vs_sma50", "px_vs_sma200", "sma50_vs_sma200",
    "rsi14", "macd_hist", "macd_hist_slope",
    "dist_52w_high", "dist_52w_low", "new_high_20d",
    "vol_ratio_5_50", "vol_ratio_20_50", "vol_spike_today",
    "up_down_vol_20", "obv_slope_20", "volatility_20", "atr_pct",
    "rs_index_20", "rs_index_60",
]

FEATURE_LABELS = {
    "ret_5d": "1-week return", "ret_20d": "1-month return", "ret_60d": "3-month return",
    "ret_120d": "6-month return", "px_vs_sma20": "Price vs 20-day average",
    "px_vs_sma50": "Price vs 50-day average", "px_vs_sma200": "Price vs 200-day average",
    "sma50_vs_sma200": "50-day vs 200-day average", "rsi14": "RSI (14)",
    "macd_hist": "MACD histogram", "macd_hist_slope": "MACD histogram change",
    "dist_52w_high": "Distance from 52-week high", "dist_52w_low": "Distance above 52-week low",
    "new_high_20d": "New 20-day high", "vol_ratio_5_50": "Volume: 1 week vs 50 days",
    "vol_ratio_20_50": "Volume: 1 month vs 50 days", "vol_spike_today": "Volume spike today",
    "up_down_vol_20": "Buying vs selling volume", "obv_slope_20": "On-balance volume trend",
    "volatility_20": "Volatility (20 days)", "atr_pct": "Average true range %",
    "rs_index_20": "Strength vs index (1 month)", "rs_index_60": "Strength vs index (3 months)",
}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def stock_features(df: pd.DataFrame, index_close: pd.Series | None = None) -> pd.DataFrame:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].astype(float)
    f = pd.DataFrame(index=df.index)
    for n in (5, 20, 60, 120):
        f[f"ret_{n}d"] = c.pct_change(n)
    sma20, sma50, sma200 = (c.rolling(n).mean() for n in (20, 50, 200))
    f["px_vs_sma20"] = c / sma20 - 1
    f["px_vs_sma50"] = c / sma50 - 1
    f["px_vs_sma200"] = c / sma200 - 1
    f["sma50_vs_sma200"] = sma50 / sma200 - 1
    f["rsi14"] = rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    hist = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["macd_hist"] = hist
    f["macd_hist_slope"] = hist.diff(5)
    hi252, lo252 = h.rolling(252, min_periods=120).max(), l.rolling(252, min_periods=120).min()
    f["dist_52w_high"] = c / hi252 - 1
    f["dist_52w_low"] = c / lo252 - 1
    f["new_high_20d"] = (c >= c.rolling(20).max()).astype(float)
    v50 = v.rolling(50).mean().replace(0, np.nan)
    f["vol_ratio_5_50"] = v.rolling(5).mean() / v50
    f["vol_ratio_20_50"] = v.rolling(20).mean() / v50
    f["vol_spike_today"] = v / v50
    direction = np.sign(c.diff()).fillna(0)
    up_vol = (v * (direction > 0)).rolling(20).sum()
    down_vol = (v * (direction < 0)).rolling(20).sum()
    f["up_down_vol_20"] = np.log((up_vol + 1) / (down_vol + 1))
    obv = (direction * v).cumsum()
    f["obv_slope_20"] = (obv - obv.shift(20)) / (v.rolling(20).sum() + 1)
    daily = c.pct_change()
    f["volatility_20"] = daily.rolling(20).std() * np.sqrt(252)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    if index_close is not None and len(index_close):
        idx = index_close.reindex(df.index).ffill()
        f["rs_index_20"] = f["ret_20d"] - idx.pct_change(20)
        f["rs_index_60"] = f["ret_60d"] - idx.pct_change(60)
    else:
        f["rs_index_20"] = 0.0
        f["rs_index_60"] = 0.0
    return f.replace([np.inf, -np.inf], np.nan)


def build_panel(prices: dict[str, pd.DataFrame], index_close: pd.Series | None,
                horizon: int = 20) -> pd.DataFrame:
    """Long table (date, symbol, features, fwd_ret, target).

    target = 1 when the stock's return over the next `horizon` trading days is
    above zero. The last `horizon` rows of each stock have no target (NaN) and are
    what we score today.
    """
    frames = []
    for sym, df in prices.items():
        if df is None or len(df) < 260:
            continue
        f = stock_features(df, index_close)
        f["close"] = df["Close"]
        f["fwd_ret"] = df["Close"].shift(-horizon) / df["Close"] - 1
        f["target"] = np.where(f["fwd_ret"].isna(), np.nan, (f["fwd_ret"] > 0).astype(float))
        f["symbol"] = sym
        frames.append(f)
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames)
    panel.index.name = "date"
    return panel.reset_index()


def heat_score(row: pd.Series) -> float:
    """0-100 'how hot is it right now': recent move, volume surge and breakout."""
    parts = [
        np.clip(row.get("ret_5d", 0) / 0.08, -1, 1),
        np.clip(row.get("ret_20d", 0) / 0.15, -1, 1),
        np.clip((row.get("vol_ratio_5_50", 1) - 1) / 1.5, -1, 1),
        np.clip((row.get("vol_spike_today", 1) - 1) / 2.0, -1, 1),
        np.clip(row.get("dist_52w_high", -0.3) / 0.15 + 1, -1, 1),
        np.clip(row.get("rs_index_20", 0) / 0.1, -1, 1),
    ]
    parts = [0.0 if pd.isna(p) else float(p) for p in parts]
    return round(50 + 50 * float(np.mean(parts)), 1)
