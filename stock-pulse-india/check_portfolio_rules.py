"""Do the tracker's rules predict anything? Checks them on 10 years of real prices.

    python check_portfolio_rules.py

For each day and stock in universe.py: did stocks in that state then do better or
worse than the average stock on the same day? The list is today's large companies,
so past winners are over-represented and every return is flattered (survivorship).
"""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import portfolio_tracker as pt
from stockpulse.universe import UNIVERSE


def close(sym):
    df = pt.attempt(lambda t: pt.yahoo(t, 10), sym + ".NS")
    return sym, None if isinstance(df, Exception) or len(df) < 400 else df["Close"]


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        P = pd.DataFrame({k: v for k, v in pool.map(close, [u[0] for u in UNIVERSE]) if v is not None})
    P = P[P.count(axis=1) > 40]            # drop odd holiday sessions
    s50, s200 = P.rolling(50, min_periods=45).mean(), P.rolling(200, min_periods=180).mean()
    low = P.rolling(250, min_periods=200).min()
    up = (P >= s200) & (s50 >= s200)
    states = {"rising trend": up, "below 200-day avg": P < s200, "25%+ above 200-day": P > 1.25 * s200,
              "50%+ above 200-day": P > 1.5 * s200, "dip in rising trend": up & (P <= 1.01 * s50),
              "near 52-week low": (P < s200) & (P <= 1.03 * low)}
    print(f"{P.shape[1]} stocks, {P.index[0]:%Y-%m-%d} to {P.index[-1]:%Y-%m-%d}")
    for h in (20, 60, 120):
        f = (P.shift(-h) / P - 1).where(s200.notna())
        edge = f.sub(f.mean(axis=1), axis=0)
        a = f.stack().dropna()
        print(f"\n{h} trading days later. All stocks: {a.mean():+.1%} on average, {(a > 0).mean():.0%} rose")
        for name, m in states.items():
            a, e = f.where(m).stack().dropna(), edge.where(m).stack().dropna()
            yr = e.groupby(e.index.get_level_values(0).year).mean()
            print(f"  {name:20} {a.mean():+6.1%}  rose {(a > 0).mean():.0%}  against same-day average "
                  f"{e.mean():+.1%} (median {e.median():+.1%}), better in {(yr > 0).sum()} of {len(yr)} years, n={len(a):,}")
