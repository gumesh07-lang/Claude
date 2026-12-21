import numpy as np
import pandas as pd

from stockpulse import fundamentals_history as fh


def _hist():
    weeks = pd.date_range("2019-01-04", "2021-12-31", freq="W-FRI")
    quarters = pd.date_range("2018-03-31", "2021-09-30", freq="QE")
    events = [q + pd.Timedelta(days=40) for q in quarters]
    page = {
        "quarters": pd.DataFrame(), "shareholding": pd.DataFrame(), "ratios": {},
        "profit-loss": pd.DataFrame({"Mar 2019": [100.0, 10.0], "Mar 2020": [120.0, 0.0]},
                                    index=["Operating Profit", "Interest"]),
        "balance-sheet": pd.DataFrame({"Mar 2019": [10.0, 90.0, 50.0], "Mar 2020": [10.0, 110.0, 30.0]},
                                      index=["Equity Capital", "Reserves", "Borrowings"]),
        "cash-flow": pd.DataFrame({"Mar 2019": [40.0]}, index=["Free Cash Flow"]),
        "ratio_table": pd.DataFrame({"Mar 2019": [18.0], "Mar 2020": [21.0]}, index=["ROCE %"]),
    }
    eps = [10 + i for i in range(len(events))]
    charts = {
        "pe": [{"metric": "Price to Earning", "values": [[d.strftime("%Y-%m-%d"), 20.0] for d in weeks]},
               {"metric": "EPS", "values": [[d.strftime("%Y-%m-%d"), e] for d, e in zip(events, eps)]}],
        "margins": [{"metric": "Quarter Sales", "values": [[q.strftime("%Y-%m-%d"), 100 + 10 * i]
                                                           for i, q in enumerate(quarters)]},
                    {"metric": "NPM", "values": [[q.strftime("%Y-%m-%d"), -1.0 if i >= len(quarters) - 2 else 5.0]
                                                 for i, q in enumerate(quarters)]}],
        "pbv": [{"metric": "Book value", "values": [[d.strftime("%Y-%m-%d"), 100.0] for d in events]}],
        "price": [{"metric": "Volume", "values": [[d.strftime("%Y-%m-%d"), 1000, {"delivery": 50}] for d in weeks]}],
    }
    return {"symbol": "TEST", "view": "consolidated", "page": page, "charts": charts}


def test_point_in_time_uses_publication_dates():
    pit = fh.point_in_time(_hist())
    # Annual figures for the year to March 2019 are public from mid-June 2019.
    assert pit["fh_de"].index[0] == pd.Timestamp("2019-03-31") + fh.ANNUAL_DELAY
    assert np.isclose(pit["fh_de"].iloc[0], 0.5)
    assert pit["fh_int_cov"].iloc[-1] == 99.0  # no interest cost
    assert np.isclose(pit["fh_roce"].iloc[-1], 21.0)
    # Quarterly sales growth is dated after the quarter's results came out.
    q = pit["fh_q_sales_yoy"]
    assert q.index[0] == pd.Timestamp("2019-03-31") + fh.YEAR_END_QUARTER_DELAY
    assert q.index[1] == pd.Timestamp("2019-06-30") + fh.QUARTER_DELAY
    assert pit["fh_loss_2q"].iloc[-1] == 1.0 and pit["fh_loss_2q"].iloc[-3] == 0.0
    assert np.isclose(pit["fh_roe"].iloc[-1], 100 * (10 + 14) / 100)  # EPS / book value
    assert np.isclose(pit["fh_eps_g"].iloc[-1], 24 / 20 - 1)  # vs four quarters earlier


def test_attach_never_peeks_ahead():
    pit = {"TEST": fh.point_in_time(_hist())}
    dates = pd.bdate_range("2019-06-01", "2021-06-30")
    panel = pd.DataFrame({"date": dates, "symbol": "TEST", "fwd_ret": 0.0, "target": 1.0})
    out = fh.attach(panel, pit)
    known = pd.Timestamp("2019-03-31") + fh.ANNUAL_DELAY
    assert out.loc[out["date"] < known, "fh_de"].isna().all()
    assert out.loc[out["date"] >= known + pd.Timedelta(days=3), "fh_de"].notna().all()
    assert {"fh_fcf_yield", "fh_deliv_rel"} <= set(out.columns)
    assert out["fh_deliv"].notna().mean() > 0.9


def test_dashboard_scores_and_nudges():
    df = pd.DataFrame({
        "fh_roe": [30.0, 5.0], "fh_roce": [30.0, 5.0], "fh_q_sales_yoy": [0.3, -0.1],
        "fh_eps_g": [0.4, -0.2], "fh_pe": [15.0, 80.0], "fh_fcf_yield": [0.05, -0.01],
        "fh_de": [0.2, 3.0], "fh_int_cov": [20.0, 1.0], "fh_deliv": [70.0, 30.0],
        "fh_deliv_avg": [50.0, 50.0], "fh_loss_2q": [0.0, 1.0]})
    sc = fh.dashboard_scores(df, pd.Series([False, False]))
    assert sc.loc[0, "fund_score"] > 0.5 > sc.loc[1, "fund_score"]
    assert sc.loc[0, "debt_score"] > 0 > sc.loc[1, "debt_score"]
    assert sc.loc[1, "red_flags"] == 3 and sc.loc[0, "red_flags"] == 0
    p = fh.nudged_probability(pd.Series([0.55, 0.55]), sc)
    assert p[0] > 0.55 > p[1]
