"""Price/volume model: learns P(stock rises over the next N days) from history.

Honest testing: the data is split by date. The model is trained on the earlier
part, a gap of `horizon` days is left out (so no training label peeks into the
test period), and it is scored on the later part it never saw. For today's
scores it is then refitted on all labelled history.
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
        self.slope = float(platt.coef_[0][0])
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


def _cross_sectional(panel: pd.DataFrame) -> pd.DataFrame:
    """Add each feature's percentile rank within its date (market-relative view)."""
    ranked = panel.groupby("date")[FEATURE_COLUMNS].rank(pct=True)
    ranked.columns = [f"{c}_xs" for c in FEATURE_COLUMNS]
    return pd.concat([panel, ranked], axis=1)


def model_columns() -> list[str]:
    return FEATURE_COLUMNS + [f"{c}_xs" for c in FEATURE_COLUMNS]


def train_and_test(panel: pd.DataFrame, horizon: int = 20, test_fraction: float = 0.25,
                   top_n: int = 10) -> tuple["CalibratedModel", ModelReport, pd.DataFrame]:
    """Train on early dates, test on later ones, refit on everything.

    Returns (fitted model, report, today's scores with column p_technical).
    """
    panel = _cross_sectional(panel)
    cols = model_columns()
    labelled = panel.dropna(subset=["target"])
    dates = np.sort(labelled["date"].unique())
    report = ModelReport()
    if len(dates) < 4 * horizon:
        raise ValueError("Not enough history to train the model.")

    split = int(len(dates) * (1 - test_fraction))
    train_dates = dates[: max(split - horizon, 1)]
    test_dates = dates[split:]
    tr = labelled[labelled["date"].isin(train_dates)]
    te = labelled[labelled["date"].isin(test_dates)]

    m = CalibratedModel(horizon).fit(tr, cols)
    p = m.predict_proba(te)
    te = te.assign(p=p)

    report.train_start, report.train_end = pd.Timestamp(train_dates[0]), pd.Timestamp(train_dates[-1])
    report.test_start, report.test_end = pd.Timestamp(test_dates[0]), pd.Timestamp(test_dates[-1])
    report.n_train, report.n_test = len(tr), len(te)
    report.base_rate = float(te["target"].mean())
    if te["target"].nunique() > 1:
        report.auc = float(roc_auc_score(te["target"], p))
    report.accuracy = float(accuracy_score(te["target"], p > 0.5))
    report.brier = float(brier_score_loss(te["target"], p))
    top = te[te.groupby("date")["p"].rank(pct=True) >= 0.9]
    report.top_decile_hit_rate = float(top["target"].mean())

    te = te.assign(bucket=pd.cut(te["p"], [0, .35, .45, .5, .55, .6, .65, 1.0]))
    report.calibration = (te.groupby("bucket", observed=True)
                          .agg(predicted=("p", "mean"), actual=("target", "mean"), count=("p", "size"))
                          .reset_index().assign(bucket=lambda d: d["bucket"].astype(str)))

    # Non-overlapping rebalance every `horizon` days: buy the top_n, hold horizon days.
    rows = []
    for d in test_dates[::horizon]:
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

    sample = te.sample(min(len(te), 4000), random_state=1)
    imp = permutation_importance(m.base, sample[cols], sample["target"], n_repeats=3,
                                 random_state=1, scoring="roc_auc")
    importance = pd.Series(imp.importances_mean, index=cols)
    # Fold the cross-sectional twin into its raw feature for a readable chart.
    report.importance = (importance.groupby(lambda c: c.removesuffix("_xs")).sum()
                         .sort_values(ascending=False))

    final = CalibratedModel(horizon).fit(labelled, cols)
    latest_date = panel["date"].max()
    today = panel[panel["date"] == latest_date].copy()
    today["p_technical"] = final.predict_proba(today)
    return final, report, today
