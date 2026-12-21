"""Do Screener fundamentals improve the picks? A walk-forward test on real history.

Compares, year by year (each year's model trained only on earlier years):

  A. Price/volume model alone (what the Backtest page tests today)
  B. A + the dashboard's fundamentals, debt and delivery nudges, replayed
     with the figures that were public on each date
  C. The model retrained with Screener's history as extra inputs
  D. Fundamentals alone: the dashboard's fundamentals + debt + delivery score

Usage:  python check_fundamentals.py [--exchange NSE] [--years 8] [--horizon 20] [--out results]

--horizon is the holding period in trading days (20 = about a month,
60 = three months, 120 = six months). Picks are made every 20 days either way.
Needs internet (Yahoo prices, Screener.in). The first run downloads about
700 Screener pages and charts (~10 minutes); they are cached for later runs.
"""
from __future__ import annotations

import argparse
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stockpulse import data, fundamentals_history as fh, model, universe
from stockpulse.combine import AGREE_THRESHOLD
from stockpulse.features import FEATURE_COLUMNS, build_panel
from stockpulse.screener import FINANCIAL_SECTORS

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 20)
HORIZON, TOP_N, STEP = 20, 10, 20  # hold HORIZON days, buy every STEP days


def picks_by_year(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Every STEP trading days buy the top 10 by `col`, hold HORIZON days."""
    rows = []
    for y, g in df.groupby(df["date"].dt.year):
        dates = np.sort(g["date"].unique())[::STEP]
        sel = g[g["date"].isin(dates)].dropna(subset=[col])
        top = sel.groupby("date", group_keys=False).apply(lambda d: d.nlargest(TOP_N, col))
        rows.append({"Year": y, "Top 10 avg return": top["fwd_ret"].mean(),
                     "All stocks avg return": sel["fwd_ret"].mean(),
                     "Top 10 rose": top["target"].mean(),
                     "Top 10 big falls": (top["fwd_ret"] < -0.10).mean(),
                     "Ranking skill (AUC)": roc_auc_score(g["target"], g[col].fillna(g[col].median()))})
    out = pd.DataFrame(rows)
    out["Beat all"] = out["Top 10 avg return"] > out["All stocks avg return"]
    return out


def summary(name: str, yr: pd.DataFrame) -> dict:
    return {"Method": name,
            "Top 10 avg return": yr["Top 10 avg return"].mean(),
            "All stocks": yr["All stocks avg return"].mean(),
            "Edge": (yr["Top 10 avg return"] - yr["All stocks avg return"]).mean(),
            "Years beating all": f"{int(yr['Beat all'].sum())} of {len(yr)}",
            "Top 10 rose": yr["Top 10 rose"].mean(),
            "Top 10 fell >10%": yr["Top 10 big falls"].mean(),
            "Avg AUC": yr["Ranking skill (AUC)"].mean()}


def information_coefficients(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per feature: average same-day rank correlation with the next HORIZON days' return."""
    dates = np.sort(df["date"].unique())[::STEP]
    sub = df[df["date"].isin(dates)]
    rows = []
    for c in cols:
        ics = []
        for _, g in sub.groupby("date"):
            g = g[[c, "fwd_ret"]].dropna()
            if len(g) >= 20 and g[c].nunique() > 2:
                ics.append(g[c].rank().corr(g["fwd_ret"].rank()))
        if ics:
            ics = np.array(ics)
            rows.append({"Feature": fh.FEATURES.get(c, (None, c))[1] if c in fh.FEATURES else c,
                         "Avg rank correlation": ics.mean(),
                         "Share of periods positive": (ics > 0).mean(),
                         "t-stat": ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))),
                         "Periods": len(ics),
                         "Coverage": df[c].notna().mean()})
    return pd.DataFrame(rows).sort_values("t-stat", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exchange", default="NSE")
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "screener_history"))
    a = ap.parse_args()
    global HORIZON
    HORIZON = a.horizon
    t0 = time.time()

    symbols = list(universe.NAMES)
    prices, index_close, _ = data.fetch_prices(symbols, a.exchange, years=10)
    print(f"Prices: {len(prices)} stocks ({time.time() - t0:.0f}s)")

    import requests
    sess, pit, missing = requests.Session(), {}, []
    for i, sym in enumerate(prices):
        h = fh.fetch_history(sym, sess, a.cache)
        if h is None:
            missing.append(sym)
            continue
        pit[sym] = fh.point_in_time(h)
        if (i + 1) % 20 == 0:
            print(f"  Screener history: {i + 1}/{len(prices)} ({time.time() - t0:.0f}s)")
    print(f"Screener history for {len(pit)} stocks; missing: {', '.join(missing) or 'none'}")

    panel = build_panel(prices, index_close, HORIZON)
    panel = fh.attach(panel, pit)
    all_feats = FEATURE_COLUMNS + fh.MODEL_FEATURES
    panel = model._cross_sectional(panel, all_feats)
    labelled = panel.dropna(subset=["target"])
    years = model.test_years(labelled, a.years)
    print(f"Testing {years[0]}-{years[-1]} on {len(labelled):,} labelled rows")

    base_cols, rich_cols = model.model_columns(), model.model_columns(all_feats)
    fa = pd.concat(te for *_, te in model.walk_forward(labelled, base_cols, HORIZON, years))
    print(f"  A done ({time.time() - t0:.0f}s)")
    fc = pd.concat(te for *_, te in model.walk_forward(labelled, rich_cols, HORIZON, years))
    print(f"  C done ({time.time() - t0:.0f}s)")

    fin = fa["symbol"].map(lambda s: universe.SECTORS.get(s, "") in FINANCIAL_SECTORS)
    sc = fh.dashboard_scores(fa, fin)
    df = fa[["date", "symbol", "fwd_ret", "target", "p"]].join(sc)
    df["p_nudged"] = fh.nudged_probability(df["p"], sc)
    df["p_rich"] = fc["p"].reindex(df.index)
    df["fund_only"] = (sc["fund_score"].fillna(0) * sc["fund_conf"] + 0.7 * sc["debt_score"].fillna(0) * sc["debt_conf"]
                       + 0.6 * sc["deliv_score"].fillna(0) * sc["deliv_conf"] - 2.3 * sc["red_flags"])
    # The dashboard sorts its table by "conviction": edge over the average stock,
    # plus sources agreeing, minus red flags.
    day = df.groupby("date")["p"]
    tech_vote = ((df["p"] - day.transform("mean")) / (2 * day.transform("std"))).clip(-1, 1)
    agree = ((tech_vote > AGREE_THRESHOLD).astype(int) + (sc["fund_score"] > AGREE_THRESHOLD).astype(int)
             + (sc["debt_score"] > AGREE_THRESHOLD).astype(int) + (sc["deliv_score"] > AGREE_THRESHOLD).astype(int))
    df["conviction"] = 100 * (df["p_nudged"] - df.groupby("date")["p_nudged"].transform("mean")) \
        + 1.5 * agree - 3 * sc["red_flags"]

    # Warning signs as filters (skip the stock) instead of a probability penalty.
    nonfin = ~fin.to_numpy(bool)
    loss = (fa["fh_loss_2q"] == 1).to_numpy()
    debt = (nonfin & ((fa["fh_de"] > 2) | (fa["fh_int_cov"] < 1.5))).to_numpy()
    df["p_skip_any"] = df["p"].where(~(loss | debt))
    df["p_skip_loss"] = df["p"].where(~loss)
    df["p_skip_debt"] = df["p"].where(~debt)
    z = np.log(df["p"] / (1 - df["p"])) - 0.35 * sc["red_flags"]
    df["p_penalty"] = 1 / (1 + np.exp(-z))

    print(f"\n=== Stocks with warning signs: next {HORIZON} days vs all (test years) ===")
    rows = []
    for name, mask in [("Two loss-making quarters", loss), ("High debt or weak interest cover", debt),
                       ("Any warning sign", loss | debt), ("No warning sign", ~(loss | debt))]:
        g = df[mask]
        rows.append({"Group": name, "Share of rows": mask.mean(), "Avg return": g["fwd_ret"].mean(),
                     "Rose": g["target"].mean(), "Fell >10%": (g["fwd_ret"] < -0.10).mean()})
    rows.append({"Group": "All stocks", "Share of rows": 1.0, "Avg return": df["fwd_ret"].mean(),
                 "Rose": df["target"].mean(), "Fell >10%": (df["fwd_ret"] < -0.10).mean()})
    flag_table = pd.DataFrame(rows)
    print(flag_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    methods = {
        "A. Price/volume model alone": "p",
        "B. A + dashboard nudges (fundamentals, debt, delivery)": "p_nudged",
        "B2. B ranked the dashboard's way (conviction)": "conviction",
        "C. Model retrained with Screener history": "p_rich",
        "D. Fundamentals, debt and delivery alone": "fund_only",
        "E1. A with warning signs as a penalty (as now)": "p_penalty",
        "E2. A, skipping stocks with any warning sign": "p_skip_any",
        "E3. A, skipping two loss-making quarters only": "p_skip_loss",
        "E4. A, skipping high debt / weak interest cover only": "p_skip_debt",
    }
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    sums, yearly = [], []
    for name, col in methods.items():
        yr = picks_by_year(df, col)
        sums.append(summary(name, yr))
        yearly.append(yr.assign(Method=name))
    sums = pd.DataFrame(sums)
    print(f"\n=== Summary (average per {HORIZON}-day holding period) ===")
    print(sums.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    yearly = pd.concat(yearly)
    print("\n=== Top-10 average return by year ===")
    print(yearly.pivot(index="Year", columns="Method", values="Top 10 avg return")
          .assign(**{"All stocks": yearly.groupby("Year")["All stocks avg return"].first()})
          .to_string(float_format=lambda x: f"{x:.3f}"))

    ic = information_coefficients(fa.join(df[["fund_score", "debt_score", "deliv_score"]]),
                                  fh.MODEL_FEATURES + ["fund_score", "debt_score", "deliv_score"])
    print(f"\n=== Which Screener figures predicted the next {HORIZON} days? (test years) ===")
    print(ic.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    edges = np.unique(np.quantile(df["p_rich"].dropna(), np.linspace(0, 1, 8)))
    cal = (df.assign(bucket=pd.cut(df["p_rich"], edges, include_lowest=True))
           .groupby("bucket", observed=True).agg(predicted=("p_rich", "mean"), actual=("target", "mean"),
                                                 count=("target", "size")))
    print("\n=== C: predicted chance vs share that rose ===")
    print(cal.to_string(float_format=lambda x: f"{x:.3f}"))

    sums.to_csv(out / f"fundamentals_summary_{a.exchange}_h{HORIZON}.csv", index=False)
    yearly.to_csv(out / f"fundamentals_yearly_{a.exchange}_h{HORIZON}.csv", index=False)
    ic.to_csv(out / f"fundamentals_ic_{a.exchange}_h{HORIZON}.csv", index=False)
    flag_table.to_csv(out / f"warning_signs_{a.exchange}_h{HORIZON}.csv", index=False)
    print(f"\nSaved to {out}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
