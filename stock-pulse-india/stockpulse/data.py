"""Price history: live from Yahoo Finance, or synthetic data for demo mode."""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .universe import INDEX_TICKERS, UNIVERSE, symbol_from_ticker, yahoo_ticker

log = logging.getLogger(__name__)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def fetch_prices(symbols: list[str], exchange: str = "NSE", years: int = 10
                 ) -> tuple[dict[str, pd.DataFrame], pd.Series, list[str]]:
    """Download daily OHLCV for each symbol plus the exchange index.

    Returns (prices by symbol, index close series, symbols that were skipped).
    """
    import yfinance as yf

    tickers = [yahoo_ticker(s, exchange) for s in symbols]
    period = f"{years}y"

    def extract(raw, t):
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            return df[OHLCV].dropna(subset=["Close"])
        except KeyError:
            return pd.DataFrame()

    # Batches of 20 with threads: a single huge request trips Yahoo's rate limit
    # and yfinance's own cache ("database is locked"), silently dropping stocks.
    prices = {}
    for i in range(0, len(tickers), 20):
        batch = tickers[i:i + 20]
        raw = yf.download(batch, period=period, interval="1d", group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for t in batch:
            df = extract(raw, t)
            if len(df) >= 260:
                prices[t] = df
    # Yahoo's BSE (.BO) history is missing or short for many large companies. They
    # trade at near-identical prices on NSE, so use the NSE series for those.
    substituted = []
    if exchange == "BSE":
        missing = [t for t in tickers if t not in prices]
        alt = {yahoo_ticker(symbol_from_ticker(t), "NSE"): t for t in missing}
        for i in range(0, len(alt), 20):
            batch = list(alt)[i:i + 20]
            raw = yf.download(batch, period=period, interval="1d", group_by="ticker",
                              auto_adjust=True, progress=False, threads=True)
            for nse_t in batch:
                df = extract(raw, nse_t)
                if len(df) >= 260:
                    prices[alt[nse_t]] = df
                    substituted.append(symbol_from_ticker(nse_t))
    if substituted:
        log.warning("BSE: used NSE prices for %d stocks: %s", len(substituted), ", ".join(substituted))
    # Second chance, one at a time, for any that failed.
    for t in [t for t in tickers if t not in prices]:
        for attempt in range(2):
            try:
                df = extract(yf.download(t, period=period, interval="1d", auto_adjust=True,
                                         progress=False, threads=False, multi_level_index=False), t)
            except Exception:  # noqa: BLE001
                df = pd.DataFrame()
            if len(df) >= 260:
                prices[t] = df
                break
            time.sleep(1 + attempt)
    out, skipped = {}, []
    for t in tickers:
        sym = symbol_from_ticker(t)
        if t not in prices:
            skipped.append(sym)
            continue
        df = prices[t]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        out[sym] = df
    prices = out
    idx = yf.download(INDEX_TICKERS[exchange], period=f"{years}y", interval="1d",
                      auto_adjust=True, progress=False)
    if isinstance(idx.columns, pd.MultiIndex):
        idx.columns = idx.columns.get_level_values(0)
    index_close = idx["Close"].dropna() if "Close" in idx else pd.Series(dtype=float)
    index_close.index = pd.to_datetime(index_close.index).tz_localize(None)
    return prices, index_close, skipped


def demo_prices(symbols: list[str] | None = None, days: int = 1500, seed: int = 42
                ) -> tuple[dict[str, pd.DataFrame], pd.Series, list[str]]:
    """Synthetic but realistic-looking prices with some momentum persistence,
    so the model has a weak, real signal to find (as in markets)."""
    rng = np.random.default_rng(seed)
    symbols = symbols or [s for s, _, _ in UNIVERSE]
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    market = rng.normal(0.0005, 0.009, days)
    index_close = pd.Series(18000 * np.exp(np.cumsum(market)), index=dates, name="Close")
    prices = {}
    for i, sym in enumerate(symbols):
        beta = rng.uniform(0.6, 1.4)
        vol = rng.uniform(0.012, 0.028)
        drift = np.zeros(days)
        regime = 0.0
        for d in range(days):  # slowly varying trend -> momentum that partly persists
            if rng.random() < 0.02:
                regime = rng.normal(0, 0.0025)
            drift[d] = regime
        rets = beta * market + drift + rng.normal(0, vol, days)
        close = rng.uniform(100, 4000) * np.exp(np.cumsum(rets))
        base_vol = rng.uniform(2e5, 5e6)
        volume = base_vol * np.exp(rng.normal(0, 0.35, days)) * (1 + 25 * np.abs(drift))
        intraday = np.abs(rng.normal(0, vol * 0.6, days))
        df = pd.DataFrame({
            "Open": close * (1 + rng.normal(0, vol / 3, days)),
            "High": close * (1 + intraday),
            "Low": close * (1 - intraday),
            "Close": close,
            "Volume": volume.round(),
        }, index=dates)
        df["High"] = df[["Open", "High", "Close"]].max(axis=1)
        df["Low"] = df[["Open", "Low", "Close"]].min(axis=1)
        prices[sym] = df
    return prices, index_close, []
