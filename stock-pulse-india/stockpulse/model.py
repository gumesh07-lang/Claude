"""Price/volume model: learns P(stock rises over the next N days) from history.

Honest testing: walk-forward by calendar year. For each recent year the model is
trained only on data that ended before that year (with a gap of `horizon` days,
so no training label peeks into it) and scored on that year. For today's scores
it is then refitted on all labelled history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from .features import FEATURE_COLUMNS


@dataclass
class ModelReport:
    train_start: pd.Timestamp | None = None
    train_end: pd.Timestamp | None = None
    test_start: pd.Timestamp | None = None
    test_end: pd.Timestamp | None = None
    n_train: int = 0
    n_test: int = 0
    auc: float = float("nan")
    accuracy: float = float("nan")
    brier: float = float("nan")
    base_rate: float = float("nan")
    top_decile_hit_rate: float = float("nan")
    top_n_avg_return: float = float("nan")
    universe_avg_return: float = float("nan")
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    importance: pd.Series = field(default_factory=pd.Series)
    yearly: pd.DataFrame = field(default_factory=pd.DataFrame)


def _make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
        random_state=7,
    )


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class CalibratedModel:
    """Gradient boosting + Platt scaling learned on the latest slice of its own
    training dates (never on the test period), so 60% means about 60%."""

    def __init__(self, horizon: int, cal_fraction: float = 0.2):
        self.horizon, self.cal_fraction = horizon, cal_fraction

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "CalibratedModel":
        self.cols = cols
        dates = np.sort(df["date"].unique())
        cut = int(len(dates) * (1 - self.cal_fraction))
        fit_part = df[df["date"].isin(dates[: max(cut - self.horizon, 1)])]
        cal_part = df[df["date"].isin(dates[cut:])]
        self.base = _make_model().fit(fit_part[cols], fit_part["target"])
        z = self._z(cal_part)
        platt = LogisticRegression().fit(z, cal_part["target"])
        # Calibration may only sharpen or soften the model, never flip it: a negative
        # slope (from one noisy slice) would turn every ranking upside down.
        self.slope = float(np.clip(platt.coef_[0][0], 0.1, 1.5))
        # Refit the trees on all rows now that the sharpness is learned.
        self.base = _make_model().fit(df[cols], df["target"])
        # The calibration slice may be a bull or bear phase; anchor the average
        # probability to the long-run share of rises instead of that phase's.
        z_all, target_rate = self._z(df).ravel(), float(df["target"].mean())
        lo, hi = -5.0, 5.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if _sigmoid(self.slope * z_all + mid).mean() < target_rate:
                lo = mid
            else:
                hi = mid
        self.intercept = (lo + hi) / 2
        return self

    def _z(self, df: pd.DataFrame) -> np.ndarray:
        p = np.clip(self.base.predict_proba(df[self.cols])[:, 1], 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return _sigmoid(self.slope * self._z(df).ravel() + self.intercept)


def _cross_sectional(panel: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Add each feature's percentile rank within its date (market-relative view)."""
    features = features or FEATURE_COLUMNS
    ranked = panel.groupby("date")[features].rank(pct=True)
    ranked.columns = [f"{c}_xs" for c in features]
    return pd.concat([panel, ranked], axis=1)


def model_columns(features: list[str] | None = None) -> list[str]:
    features = features or FEATURE_COLUMNS
    return features + [f"{c}_xs" for c in features]


MAX_TRAIN_ROWS = 150_000  # subsample for speed; plenty for ~25 features


def _subsample(df: pd.DataFrame, n: int = MAX_TRAIN_ROWS) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=1)


def test_years(labelled: pd.DataFrame, max_test_years: int = 5, min_train_years: float = 2.0) -> list[int]:
    first = labelled["date"].min()
    years = sorted(labelled["date"].dt.year.unique())
    return [y for y in years
            if (pd.Timestamp(f"{y}-01-01") - first).days >= 365 * min_train_years][-max_test_years:]


def walk_forward(labelled: pd.DataFrame, cols: list[str], horizon: int, years: list[int]):
    """Yield (year, model, training rows, test rows with column p) for each test year.

    The model for a year sees only rows dated before that year, less a gap of
    1.5 x horizon days so no training label overlaps the test year."""
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        cutoff = start - pd.Timedelta(days=int(horizon * 1.5))
        tr = labelled[labelled["date"] < cutoff]
        te = labelled[labelled["date"].dt.year == y]
        if len(te) < 200 or tr["target"].nunique() < 2:
            continue
        m = CalibratedModel(horizon).fit(_subsample(tr), cols)
        yield y, m, tr, te.assign(p=m.predict_proba(te))


def train_and_test(panel: pd.DataFrame, horizon: int = 20, max_test_years: int = 5,
                   min_train_years: float = 2.0, top_n: int = 10
                   ) -> tuple["CalibratedModel", ModelReport, pd.DataFrame]:
    """Walk-forward test, then refit on everything.

    For each of the last `max_test_years` calendar years (as many as the history
    allows), train only on data that ended `horizon` days before that year began,
    and score the year. One lucky or unlucky year can't decide the verdict.

    Returns (fitted model, report, today's scores with column p_technical).
    """
    panel = _cross_sectional(panel)
    cols = model_columns()
    labelled = panel.dropna(subset=["target"])
    report = ModelReport()
    first = labelled["date"].min()
    years = test_years(labelled, max_test_years, min_train_years)
    if not years:
        raise ValueError("Not enough history to train and test the model.")

    folds, yearly, last_model = [], [], None
    for y, m, tr, te in walk_forward(labelled, cols, horizon, years):
        folds.append(te)
        last_model = m
        dts = np.sort(te["date"].unique())[::horizon]
        sel = te[te["date"].isin(dts)]
        top = sel.groupby("date", group_keys=False).apply(lambda d: d.nlargest(top_n, "p"))
        yearly.append({
            "Year": str(y),
            "Ranking skill (AUC)": roc_auc_score(te["target"], te["p"]) if te["target"].nunique() > 1 else np.nan,
            "Top picks avg return": top["fwd_ret"].mean(),
            "All stocks avg return": sel["fwd_ret"].mean(),
            "Top picks rose": top["target"].mean(),
            "All stocks rose": sel["target"].mean(),
        })
        if report.train_end is None:
            report.train_end = pd.Timestamp(tr["date"].max())
    if not folds:
        raise ValueError("Not enough history to train and test the model.")
    te = pd.concat(folds)
    report.yearly = pd.DataFrame(yearly)
    report.yearly["Top picks beat all"] = report.yearly["Top picks avg return"] > report.yearly["All stocks avg return"]

    report.train_start = pd.Timestamp(first)
    report.test_start, report.test_end = pd.Timestamp(te["date"].min()), pd.Timestamp(te["date"].max())
    report.n_train, report.n_test = len(labelled), len(te)
    report.base_rate = float(te["target"].mean())
    p = te["p"].to_numpy()
    if te["target"].nunique() > 1:
        report.auc = float(roc_auc_score(te["target"], p))
    report.accuracy = float(accuracy_score(te["target"], p > 0.5))
    report.brier = float(brier_score_loss(te["target"], p))
    top = te[te.groupby("date")["p"].rank(pct=True) >= 0.9]
    report.top_decile_hit_rate = float(top["target"].mean())

    edges = np.unique(np.quantile(p, np.linspace(0, 1, 8)))
    te = te.assign(bucket=pd.cut(te["p"], edges, include_lowest=True))
    report.calibration = (te.groupby("bucket", observed=True)
                          .agg(predicted=("p", "mean"), actual=("target", "mean"), count=("p", "size"))
                          .reset_index().assign(bucket=lambda d: d["bucket"].astype(str)))

    # Non-overlapping rebalance every `horizon` days: buy the top_n, hold horizon days.
    rows = []
    for d in np.sort(te["date"].unique())[::horizon]:
        day = te[te["date"] == d]
        if len(day) < top_n:
            continue
        picks = day.nlargest(top_n, "p")
        rows.append({"date": pd.Timestamp(d), "top_n": picks["fwd_ret"].mean(),
                     "universe": day["fwd_ret"].mean()})
    curve = pd.DataFrame(rows)
    if not curve.empty:
        report.top_n_avg_return = float(curve["top_n"].mean())
        report.universe_avg_return = float(curve["universe"].mean())
        curve["Model top picks"] = (1 + curve["top_n"]).cumprod()
        curve["All stocks (equal weight)"] = (1 + curve["universe"]).cumprod()
    report.equity_curve = curve

    last = folds[-1]
    sample = last.sample(min(len(last), 4000), random_state=1)
    imp = permutation_importance(last_model.base, sample[cols], sample["target"], n_repeats=3,
                                 random_state=1, scoring="roc_auc")
    importance = pd.Series(imp.importances_mean, index=cols)
    # Fold the cross-sectional twin into its raw feature for a readable chart.
    report.importance = (importance.groupby(lambda c: c.removesuffix("_xs")).sum()
                         .sort_values(ascending=False))

    final = CalibratedModel(horizon).fit(_subsample(labelled), cols)
    latest_date = panel["date"].max()
    today = panel[panel["date"] == latest_date].copy()
    today["p_technical"] = final.predict_proba(today)
    return final, report, today
