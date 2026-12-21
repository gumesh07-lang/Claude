"""Is the model over-confident in extreme situations? A walk-forward test on real prices.

Checks two kinds of unusual day, 2019 to 2026, with each year's model trained
only on earlier years:

  * a sell-off on a volume spike: one day's volume at least 5x (or 10x) the
    50-day average, with the price down at least 3% that day;
  * a stock far outside what the model has seen: several signals beyond the
    1st-99th percentile range of the training data at once.

For each, compares the model's average probability with how often those stocks
really rose, and their returns with all stocks.

Usage: python check_extremes.py [--exchange NSE] [--years 8]
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd

from stockpulse import data, forecast, model, universe
from stockpulse.features import FEATURE_COLUMNS, build_panel

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
HORIZON, TOP_N = 20, 10


def describe(name: str, g: pd.DataFrame) -> dict:
    return {"Group": name, "Rows": len(g), "Stock-days share": len(g) / N_ALL,
            "Avg model probability": g["p"].mean(), "Actually rose (20d)": g["target"].mean(),
            "Over-confidence (pts)": 100 * (g["p"].mean() - g["target"].mean()),
            "Avg return 5d": g["fwd_ret_5"].mean(), "Avg return 20d": g["fwd_ret"].mean(),
            "Fell >10% (20d)": (g["fwd_ret"] < -0.10).mean()}


def main():
    global N_ALL
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="NSE")
    ap.add_argument("--years", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    prices, index_close, _ = data.fetch_prices(list(universe.NAMES), a.exchange, years=10)
    panel = build_panel(prices, index_close, HORIZON)
    panel = forecast.add_targets(panel, (5,))
    panel["ret_1d"] = panel.sort_values(["symbol", "date"]).groupby("symbol")["close"].pct_change()
    panel = model._cross_sectional(panel)
    labelled = panel.dropna(subset=["target"])
    years = model.test_years(labelled, a.years)
    te = pd.concat(t for *_, t in model.walk_forward(labelled, model.model_columns(), HORIZON, years))
    print(f"{len(prices)} stocks, tested {years[0]}-{years[-1]}, {len(te):,} stock-days ({time.time() - t0:.0f}s)")
    N_ALL = len(te)

    # Signals beyond the range seen before the test period began.
    before = labelled[labelled["date"] < pd.Timestamp(f"{years[0]}-01-01")]
    lo, hi = before[FEATURE_COLUMNS].quantile(0.01), before[FEATURE_COLUMNS].quantile(0.99)
    te["n_extreme"] = ((te[FEATURE_COLUMNS] < lo) | (te[FEATURE_COLUMNS] > hi)).sum(axis=1)

    spike5 = (te["vol_spike_today"] >= 5) & (te["ret_1d"] <= -0.03)
    spike10 = (te["vol_spike_today"] >= 10) & (te["ret_1d"] <= -0.03)
    # Within 5 trading days after such a day (the dashboard would still show it).
    te = te.sort_values(["symbol", "date"])
    recent5 = spike5.groupby(te["symbol"]).transform(lambda s: s.rolling(5, min_periods=1).max()).astype(bool)
    groups = [("All stock-days", te.index == te.index)]
    groups += [(f"{k}+ signals beyond the training range", te["n_extreme"] >= k) for k in (3, 5, 7)]
    groups += [("Volume >=5x with a 3%+ fall that day", spike5), ("Volume >=10x with a 3%+ fall that day", spike10),
               ("Within 5 days after a >=5x volume sell-off", recent5)]
    print("\n=== Every stock-day ===")
    print(pd.DataFrame([describe(n, te[m]) for n, m in groups]).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))

    # The model's top 10 every 20 days: did the extreme ones do worse than the others?
    dates = np.sort(te["date"].unique())[::HORIZON]
    top = te[te["date"].isin(dates)].groupby("date", group_keys=False).apply(lambda d: d.nlargest(TOP_N, "p"))
    t_groups = [("All top-10 picks", top.index == top.index)]
    t_groups += [(f"Top picks with {k}+ extreme signals", top["n_extreme"] >= k) for k in (3, 5)]
    t_groups += [("Top picks after a >=5x volume sell-off", top.index.isin(te.index[recent5])),
                 ("Other top picks", ~top.index.isin(te.index[recent5]) & (top["n_extreme"] < 3))]
    N_ALL = len(top)
    print("\n=== The model's top-10 picks (every 20 trading days) ===")
    print(pd.DataFrame([describe(n, top[m]) for n, m in t_groups]).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
