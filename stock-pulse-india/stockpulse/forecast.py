"""Expected return and chance of rising over several holding periods.

For each period (in trading days) two models learn from the same price and
volume signals as the main model:

* a calibrated classifier for the chance the price is higher at the end of the
  period (the same method as the main model), and
* a regressor for the expected return over the period. Returns are clipped at
  the 1st and 99th percentiles before training, so a few huge moves (a stock
  that doubled) don't dominate the average.

Both are tested the same honest way as the main model: year by year, each
year's models trained only on earlier years, so the accuracy shown on the
Backtest page is on data the models never saw.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from . import model

HORIZONS = (5, 20, 30, 60)   # trading days: about 1 week, 1 month, 6 weeks, 3 months
TEST_YEARS = 3               # fewer test years than the main model, to keep scans quick
MAX_ROWS = 100_000
STEP, TOP_N = 20, 10


def label(h: int) -> str:
    return f"{h} days"


def _regressor() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=400,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=7)


class ReturnModel:
    """Gradient boosting for the expected return, made realistic in two steps.

    1. Market level: the model can't time the whole market, so every forecast is
       centred on the long-run average return for the period.
    2. Stock vs stock: raw forecasts spread stocks far too widely. The model is
       trained on the earlier 80% of its dates and checked on the latest 20%;
       the slope of actual on forecast there, comparing stocks on the same day,
       shrinks the spread. It is kept between 0.1 and 1, so the ranking is
       never thrown away or flipped by one noisy slice.

    forecast = long-run average + slope x (raw forecast - that day's average raw forecast)
    """

    MIN_SLOPE, MAX_SLOPE = 0.1, 1.0

    def __init__(self, horizon: int, cal_fraction: float = 0.2):
        self.horizon, self.cal_fraction = horizon, cal_fraction

    @staticmethod
    def _demean(values, dates) -> np.ndarray:
        v = pd.Series(np.asarray(values, dtype=float))
        return (v - v.groupby(np.asarray(dates)).transform("mean")).to_numpy()

    def fit(self, df: pd.DataFrame, cols: list[str], target: str) -> "ReturnModel":
        self.cols = cols
        y = df[target]
        self.lo, self.hi = float(y.quantile(0.01)), float(y.quantile(0.99))
        yc = y.clip(self.lo, self.hi)
        dates = np.sort(df["date"].unique())
        cut = int(len(dates) * (1 - self.cal_fraction))
        fit_rows = df["date"].isin(dates[: max(cut - self.horizon, 1)]).to_numpy()
        cal_rows = df["date"].isin(dates[cut:]).to_numpy()
        self.slope = self.MAX_SLOPE
        if fit_rows.sum() > 1000 and cal_rows.sum() > 1000:
            reg = _regressor().fit(df.loc[fit_rows, cols], yc[fit_rows])
            cal_dates = df.loc[cal_rows, "date"].to_numpy()
            f = self._demean(reg.predict(df.loc[cal_rows, cols]), cal_dates)
            a = self._demean(yc[cal_rows].to_numpy(), cal_dates)
            var = float(np.var(f))
            if var > 0:
                self.slope = float(np.clip(np.mean(f * a) / var, self.MIN_SLOPE, self.MAX_SLOPE))
        self.reg = _regressor().fit(df[cols], yc)
        self.level = float(yc.mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raw = self._demean(self.reg.predict(df[self.cols]), df["date"].to_numpy())
        return np.clip(self.level + self.slope * raw, self.lo, self.hi)


@dataclass
class ForecastReport:
    """Out-of-sample accuracy, one row per holding period."""
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration: dict = field(default_factory=dict)   # h -> predicted vs actual return by bucket


def add_targets(panel: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """fwd_ret_{h} and up_{h} for each horizon, from the panel's close prices."""
    panel = panel.sort_values(["symbol", "date"]).copy()
    close = panel.groupby("symbol")["close"]
    for h in horizons:
        fwd = close.shift(-h) / panel["close"] - 1
        panel[f"fwd_ret_{h}"] = fwd
        panel[f"up_{h}"] = np.where(fwd.isna(), np.nan, (fwd > 0).astype(float))
    return panel.sort_index()


def _mean_rank_corr(df: pd.DataFrame, pred: str, actual: str) -> float:
    dates = np.sort(df["date"].unique())[::STEP]
    vals = []
    for _, g in df[df["date"].isin(dates)].groupby("date"):
        if len(g) >= 20:
            vals.append(g[pred].rank().corr(g[actual].rank()))
    return float(np.mean(vals)) if vals else float("nan")


def _evaluate(te: pd.DataFrame, h: int) -> tuple[dict, pd.DataFrame]:
    y, up = te[f"fwd_ret_{h}"], te[f"up_{h}"]
    dates = np.sort(te["date"].unique())[::STEP]
    sel = te[te["date"].isin(dates)]
    top = sel.groupby("date", group_keys=False).apply(lambda d: d.nlargest(TOP_N, "exp_ret"))
    row = {
        "Period": label(h),
        "Chance of rising: skill (AUC)": roc_auc_score(up, te["p_up"]) if up.nunique() > 1 else np.nan,
        "Expected return: rank correlation": _mean_rank_corr(te, "exp_ret", f"fwd_ret_{h}"),
        "Top 10 by expected return": top[f"fwd_ret_{h}"].mean(),
        "All stocks": sel[f"fwd_ret_{h}"].mean(),
        "Avg predicted (top 10)": top["exp_ret"].mean(),
        "Top 10 rose": top[f"up_{h}"].mean(),
        "Avg chance shown (top 10)": top["p_up"].mean(),
    }
    edges = np.unique(np.quantile(te["exp_ret"], np.linspace(0, 1, 6)))
    cal = (te.assign(bucket=pd.cut(te["exp_ret"], edges, include_lowest=True))
           .groupby("bucket", observed=True)
           .agg(predicted=("exp_ret", "mean"), actual=(f"fwd_ret_{h}", "mean"),
                rose=(f"up_{h}", "mean"), count=("exp_ret", "size"))
           .reset_index().assign(bucket=lambda d: d["bucket"].astype(str)))
    return row, cal


def run(panel: pd.DataFrame, horizons=HORIZONS, known_prob: dict[int, pd.Series] | None = None,
        test_years: int = TEST_YEARS) -> tuple[pd.DataFrame, ForecastReport]:
    """Train, test and score today's stocks for each horizon.

    panel: from features.build_panel (any horizon). known_prob: {horizon: Series
    of today's probability by symbol} to reuse the main model's figure, so the
    table never shows two different chances for the same period.

    Returns (today's forecasts: symbol, exp_ret_{h}, p_up_{h} ..., report).
    """
    known_prob = known_prob or {}
    cols = model.model_columns()
    panel = add_targets(model._cross_sectional(panel), horizons)
    latest = panel["date"].max()
    today = panel[panel["date"] == latest][["symbol"]].copy()
    rows, cals = [], {}
    for h in horizons:
        y, up = f"fwd_ret_{h}", f"up_{h}"
        lab = panel.drop(columns=["target"]).dropna(subset=[y]).rename(columns={up: "target"})
        years = model.test_years(lab, test_years)
        folds = []
        for yr in years:
            cutoff = pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=int(h * 1.5))
            tr = model._subsample(lab[lab["date"] < cutoff], MAX_ROWS)
            te = lab[lab["date"].dt.year == yr]
            if len(te) < 200 or tr["target"].nunique() < 2:
                continue
            clf = model.CalibratedModel(h).fit(tr, cols)
            reg = ReturnModel(h).fit(tr, cols, y)
            folds.append(te.assign(p_up=clf.predict_proba(te), exp_ret=reg.predict(te)).rename(
                columns={"target": up}))
        if folds:
            row, cal = _evaluate(pd.concat(folds), h)
            row["Test years"] = f"{years[0]}–{years[-1]}"
            rows.append(row)
            cals[h] = cal
        full = model._subsample(lab, MAX_ROWS)
        reg = ReturnModel(h).fit(full, cols, y)
        now = panel[panel["date"] == latest]
        today[f"exp_ret_{h}"] = reg.predict(now)
        if h in known_prob:
            today[f"p_up_{h}"] = today["symbol"].map(known_prob[h]).to_numpy()
        else:
            clf = model.CalibratedModel(h).fit(full, cols)
            today[f"p_up_{h}"] = clf.predict_proba(now)
    return today.reset_index(drop=True), ForecastReport(pd.DataFrame(rows), cals)


def cell(exp_ret: float, p_up: float) -> str:
    """'+2.1% (58%)' for the table."""
    if pd.isna(exp_ret) or pd.isna(p_up):
        return "–"
    return f"{exp_ret:+.1%} ({p_up:.0%})"
