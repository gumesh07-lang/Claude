"""Live track record: log each day's picks, then grade them against real prices.

Every daily scan appends one row per scanned stock (picks and non-picks, so
there's a fair "all stocks" comparison): its rank, probabilities and forecasts
as shown that evening. On later days, once enough trading days have passed,
the realised return is filled in:

    entry = the next trading day's opening price (the scan runs after the close,
            so the earliest you could buy is the next morning)
    exit  = the closing price h trading days after the scan date

Rows are never changed after they're logged, except to fill in those returns.
A re-run for a date already logged keeps the first record.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .forecast import HORIZONS

REPO, BRANCH, FILE = "gumesh07-lang/Claude", "pick-log", "picks.csv"
TOP_N = 10
ID_COLUMNS = ["as_of", "exchange", "symbol"]


def url() -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{FILE}"


def rows_from_scan(scan, table: pd.DataFrame) -> pd.DataFrame:
    """One row per scanned stock, as the dashboard showed it (default settings)."""
    t = table.copy()
    researched = t[t["researched"]].sort_values("conviction", ascending=False)
    rank = pd.Series(np.arange(1, len(researched) + 1), index=researched["symbol"])
    out = pd.DataFrame({
        "as_of": pd.Timestamp(scan.as_of).strftime("%Y-%m-%d"),
        "logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "exchange": scan.exchange,
        "symbol": t["symbol"],
        "close": t["close"],
        "researched": t["researched"],
        "rank": t["symbol"].map(rank),
        "top10": t["symbol"].map(rank).le(TOP_N),
        "p_technical": t["p_technical"],
        "p_final": t["p_final"],
        "agree_count": t["agree_count"],
        "red_flags": t["red_flags"].map(len),
        "cautions": t["cautions"].map(lambda c: len(c) if isinstance(c, list) else 0)
        if "cautions" in t else 0,
        "n_extreme": t["n_extreme"] if "n_extreme" in t else np.nan,
        "quality": t.get("quality"),
    })
    for h in HORIZONS:
        for c in (f"exp_ret_{h}", f"p_up_{h}"):
            out[c] = t[c] if c in t else np.nan
    for h in HORIZONS:
        out[f"ret_{h}"] = np.nan
    return out.reset_index(drop=True)


def append(log: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Add a day's rows; if that date and exchange are already logged, keep the first record."""
    if log is None or log.empty:
        return new.copy()
    done = set(zip(log["as_of"], log["exchange"]))
    fresh = new[[(d, e) not in done for d, e in zip(new["as_of"], new["exchange"])]]
    return pd.concat([log, fresh], ignore_index=True)


def grade(log: pd.DataFrame, prices: dict[str, pd.DataFrame], exchange: str) -> pd.DataFrame:
    """Fill in realised returns for rows of `exchange` whose holding period has ended."""
    log = log.copy()
    for h in HORIZONS:
        if f"ret_{h}" not in log:
            log[f"ret_{h}"] = np.nan
    mine = log["exchange"] == exchange
    for sym, idx in log[mine].groupby("symbol").groups.items():
        df = prices.get(sym)
        if df is None or df.empty:
            continue
        dates = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        opens, closes = df["Open"].to_numpy(float), df["Close"].to_numpy(float)
        for i in idx:
            pos = dates.searchsorted(pd.Timestamp(log.at[i, "as_of"]), side="right")  # next trading day
            if pos >= len(dates) or not opens[pos] > 0:
                continue
            for h in HORIZONS:
                col = f"ret_{h}"
                exit_pos = pos - 1 + h
                if pd.isna(log.at[i, col]) and exit_pos < len(dates):
                    log.at[i, col] = closes[exit_pos] / opens[pos] - 1
    return log


def _rank_corr(g: pd.DataFrame, a: str, b: str) -> float:
    g = g[[a, b]].dropna()
    return g[a].rank().corr(g[b].rank()) if len(g) >= 20 else np.nan


def summary(log: pd.DataFrame) -> pd.DataFrame:
    """Per exchange and holding period: how the top 10 did against all stocks."""
    rows = []
    for ex, g in log.groupby("exchange"):
        for h in HORIZONS:
            r = f"ret_{h}"
            graded = g.dropna(subset=[r])
            days = graded["as_of"].nunique()
            if not days:
                rows.append({"Exchange": ex, "Period": f"{h} days", "Days graded": 0,
                             "Days logged": g["as_of"].nunique()})
                continue
            per_day = []
            for d, day in graded.groupby("as_of"):
                top = day[day["top10"].astype(bool)]
                per_day.append({"top": top[r].mean(), "all": day[r].mean(),
                                "rose": top[r].gt(0).mean(), "chance": top[f"p_up_{h}"].mean(),
                                "forecast": top[f"exp_ret_{h}"].mean(),
                                "corr": _rank_corr(day, f"exp_ret_{h}", r)})
            p = pd.DataFrame(per_day)
            rows.append({
                "Exchange": ex, "Period": f"{h} days", "Days graded": days,
                "Days logged": g["as_of"].nunique(),
                "Top 10 avg return": p["top"].mean(), "All stocks avg return": p["all"].mean(),
                "Edge": (p["top"] - p["all"]).mean(),
                "Days top 10 beat all": (p["top"] > p["all"]).mean(),
                "Top 10 rose": p["rose"].mean(), "Chance up shown (top 10)": p["chance"].mean(),
                "Forecast (top 10)": p["forecast"].mean(),
                "Forecast rank correlation": p["corr"].mean(),
            })
    return pd.DataFrame(rows)


def daily(log: pd.DataFrame, h: int = 20) -> pd.DataFrame:
    """Per scan date: top 10 vs all stocks over h days (graded dates only)."""
    r = f"ret_{h}"
    g = log.dropna(subset=[r])
    if g.empty:
        return pd.DataFrame(columns=["as_of", "exchange", "Top 10", "All stocks"])
    out = (g.groupby(["as_of", "exchange"])
           .apply(lambda d: pd.Series({"Top 10": d.loc[d["top10"].astype(bool), r].mean(),
                                       "All stocks": d[r].mean()}))
           .reset_index())
    return out


def load(path_or_url) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path_or_url, dtype={"as_of": str, "exchange": str, "symbol": str})
    except Exception:  # noqa: BLE001
        return None


def save(log: pd.DataFrame, path) -> None:
    log.to_csv(path, index=False, float_format="%.6g")
