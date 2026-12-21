"""How accurate are the expected-return forecasts? A walk-forward test on real prices.

Usage: python check_forecast.py [--exchange NSE] [--years 8]
Each year's models are trained only on earlier years. Needs internet (Yahoo).
"""
import argparse
import time
import warnings

import pandas as pd

from stockpulse import data, forecast, universe
from stockpulse.features import build_panel

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)

ap = argparse.ArgumentParser()
ap.add_argument("--exchange", default="NSE")
ap.add_argument("--years", type=int, default=8)
a = ap.parse_args()
t0 = time.time()
prices, index_close, _ = data.fetch_prices(list(universe.NAMES), a.exchange, years=10)
panel = build_panel(prices, index_close, 20)
today, rep = forecast.run(panel, test_years=a.years)
print(f"{len(prices)} stocks, {time.time() - t0:.0f}s\n")
print(rep.summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
for h, cal in rep.calibration.items():
    print(f"\n{forecast.label(h)}: forecast vs actual, stocks grouped by forecast")
    print(cal.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
top = today.sort_values("exp_ret_20", ascending=False).head(10)
print("\nToday's top 10 by 20-day expected return:")
print(pd.DataFrame({"Symbol": top["symbol"], **{forecast.label(h): [forecast.cell(e, p) for e, p in
      zip(top[f"exp_ret_{h}"], top[f"p_up_{h}"])] for h in forecast.HORIZONS}}).to_string(index=False))
