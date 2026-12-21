import numpy as np
import pandas as pd

from stockpulse import data, forecast
from stockpulse.features import build_panel
from stockpulse.universe import UNIVERSE


def test_targets_look_forward_per_stock():
    dates = pd.bdate_range("2024-01-01", periods=10)
    panel = pd.DataFrame({"date": list(dates) * 2, "symbol": ["A"] * 10 + ["B"] * 10,
                          "close": list(range(100, 110)) + list(range(200, 190, -1))})
    out = forecast.add_targets(panel, horizons=(5,))
    a = out[out["symbol"] == "A"].reset_index(drop=True)
    assert np.isclose(a.loc[0, "fwd_ret_5"], 105 / 100 - 1)
    assert a["fwd_ret_5"].tail(5).isna().all()          # no peeking past the last day
    b = out[out["symbol"] == "B"].reset_index(drop=True)
    assert b.loc[0, "up_5"] == 0.0


def test_run_scores_every_stock_for_every_period():
    symbols = [s for s, _, _ in UNIVERSE][:25]
    prices, index_close, _ = data.demo_prices(symbols, days=900)
    panel = build_panel(prices, index_close, 20)
    known = pd.Series(0.6, index=symbols)
    today, rep = forecast.run(panel, horizons=(5, 20), known_prob={20: known}, test_years=1)
    assert len(today) == len(prices)
    assert today[["exp_ret_5", "p_up_5", "exp_ret_20", "p_up_20"]].notna().all().all()
    assert (today["p_up_20"] == 0.6).all()               # main model's figure reused
    assert today["p_up_5"].between(0, 1).all()
    assert set(rep.summary["Period"]) <= {"5 days", "20 days"}


def test_cell_format():
    assert forecast.cell(0.0213, 0.58) == "+2.1% (58%)"
    assert forecast.cell(-0.004, 0.47) == "-0.4% (47%)"
    assert forecast.cell(np.nan, 0.5) == "–"
