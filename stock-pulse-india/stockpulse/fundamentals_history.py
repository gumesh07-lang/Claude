"""Point-in-time company figures from Screener.in, for testing against history.

The live dashboard scores today's fundamentals, debt and delivery. To test
whether those scores would have helped in past years, we need what was known
*on each past date*, not today's figures. Screener.in has it:

* its chart data: weekly P/E, price-to-book, EV/EBITDA, market cap/sales and
  delivery %, plus trailing-twelve-month EPS, sales, EBITDA and book value, each
  dated when Screener recorded it (after the results came out);
* quarterly sales and margins, dated by quarter end (we add a reporting delay);
* the company page's annual tables (debt, interest, ROCE, free cash flow),
  dated by year end (we add a reporting delay).

Every figure is only used from the date it would have been public, so the test
never peeks at results that weren't out yet. Screener's history reflects later
restatements, which slightly flatters any test; promoter and institutional
holdings only go back three years, so they are left out.
"""
from __future__ import annotations

import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import screener
from .research import UA

CHARTS = {
    "pe": "Price to Earning-Median PE-EPS",
    "margins": "GPM-OPM-NPM-Quarter Sales",
    "pbv": "Price to book value-Median PBV-Book value",
    "mcap_sales": "Market Cap to Sales-Median Market Cap to Sales-Sales",
    "ev": "EV Multiple-Median EV Multiple-EBITDA",
    "price": "Price-DMA50-DMA200-Volume",
}
# Screener's chart metric name -> our series name.
METRICS = {
    "Price to Earning": "pe", "EPS": "eps_ttm", "Quarter Sales": "q_sales",
    "OPM": "q_opm", "NPM": "q_npm", "Price to book value": "pbv", "Book value": "book_value",
    "Market Cap to Sales": "mcap_sales", "Sales": "sales_ttm", "EV Multiple": "ev_ebitda",
    "EBITDA": "ebitda_ttm",
}
QUARTER_DELAY = pd.Timedelta(days=45)        # quarterly results: 45 days after quarter end
YEAR_END_QUARTER_DELAY = pd.Timedelta(days=60)  # March quarter / annual: 60 days
ANNUAL_DELAY = pd.Timedelta(days=75)         # annual report figures (balance sheet, cash flow)

# How long a figure stays usable before it counts as missing.
STALE = {"weekly": pd.Timedelta(days=21), "event": pd.Timedelta(days=200),
         "annual": pd.Timedelta(days=450)}

FEATURES = {  # name: (freshness group, plain label)
    "fh_pe": ("weekly", "P/E"),
    "fh_pe_rel": ("weekly", "P/E vs its own 3-year median"),
    "fh_pbv": ("weekly", "Price to book"),
    "fh_ev_ebitda": ("weekly", "EV / EBITDA"),
    "fh_mcap_sales": ("weekly", "Market cap / sales"),
    "fh_eps_g": ("event", "EPS growth, 1 year (trailing 12 months)"),
    "fh_sales_g": ("event", "Sales growth, 1 year (trailing 12 months)"),
    "fh_ebitda_g": ("event", "EBITDA growth, 1 year"),
    "fh_roe": ("event", "Return on equity (EPS / book value)"),
    "fh_q_sales_yoy": ("event", "Quarterly sales vs a year ago"),
    "fh_q_opm_chg": ("event", "Operating margin change vs a year ago"),
    "fh_q_npm": ("event", "Net margin (latest quarter)"),
    "fh_loss_2q": ("event", "Losses in the last two quarters"),
    "fh_roce": ("annual", "Return on capital employed"),
    "fh_de": ("annual", "Debt to equity"),
    "fh_int_cov": ("annual", "Interest coverage"),
    "fh_fcf": ("annual", "Free cash flow (₹ crore)"),
    "fh_deliv": ("weekly", "Delivery %"),
    "fh_deliv_avg": ("weekly", "Delivery %, previous 6 weeks"),
}
MODEL_FEATURES = [f for f in FEATURES if f not in ("fh_fcf", "fh_deliv_avg")] + ["fh_fcf_yield", "fh_deliv_rel"]


# ---------------------------------------------------------------- download

def _get(session, url, **params):
    for attempt in range(3):
        try:
            r = session.get(url, params=params or None, headers=UA, timeout=20)
        except Exception:  # noqa: BLE001
            time.sleep(2 + attempt * 3)
            continue
        if r.status_code == 429:
            time.sleep(10 + attempt * 10)
            continue
        return r
    return None


def fetch_history(symbol: str, session=None, cache_dir: Path | None = None, pause: float = 0.6) -> dict | None:
    """Company page tables + chart histories for one stock (cached on disk)."""
    import requests
    cache = Path(cache_dir) / f"{symbol.replace('&', '_')}.pkl" if cache_dir else None
    if cache and cache.exists():
        return pickle.loads(cache.read_bytes())
    s = session or requests.Session()
    out = None
    for view in ("consolidated/", ""):
        r = _get(s, screener.BASE.format(sym=symbol.replace("&", "%26"), view=view))
        if r is None or r.status_code != 200:
            continue
        page = screener.parse_page(r.text)
        if page["quarters"].empty or page["quarters"].notna().sum().sum() <= 10:
            continue
        page["ratio_table"] = screener.parse_section(r.text, "ratios")
        m = re.search(r'data-company-id="(\d+)"', r.text)
        if not m:
            continue
        out = {"symbol": symbol, "view": "consolidated" if view else "standalone",
               "page": page, "charts": {}}
        for key, q in CHARTS.items():
            time.sleep(pause)
            rr = _get(s, f"https://www.screener.in/api/company/{m.group(1)}/chart/",
                      q=q, days=10000, consolidated="true" if view else "false")
            try:
                out["charts"][key] = rr.json().get("datasets", []) if rr is not None and rr.status_code == 200 else []
            except ValueError:
                out["charts"][key] = []
        break
    if cache and out is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(pickle.dumps(out))
    return out


# ---------------------------------------------------------------- parsing

def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def chart_series(hist: dict) -> dict[str, pd.Series]:
    """All chart datasets as date-indexed float Series (plus delivery %)."""
    out: dict[str, pd.Series] = {}
    for datasets in hist.get("charts", {}).values():
        for ds in datasets:
            metric, vals = ds.get("metric"), ds.get("values") or []
            if not vals:
                continue
            idx = pd.to_datetime([v[0] for v in vals], errors="coerce")
            if metric == "Volume":
                deliv = [(v[2] or {}).get("delivery") if len(v) > 2 and isinstance(v[2], dict) else None
                         for v in vals]
                s = pd.Series([_num(x) for x in deliv], index=idx)
                out["delivery"] = s[s.index.notna()].dropna().sort_index()
                continue
            name = METRICS.get(metric)
            if name is None:
                continue
            s = pd.Series([_num(v[1]) for v in vals], index=idx)
            s = s[s.index.notna()].dropna().sort_index()
            out[name] = s[~s.index.duplicated(keep="last")]
    return out


def _period_end(label: str) -> pd.Timestamp | None:
    try:
        return pd.to_datetime(label, format="%b %Y") + pd.offsets.MonthEnd(0)
    except (ValueError, TypeError):
        return None


def annual_series(df: pd.DataFrame, *names: str) -> pd.Series:
    """A row of an annual table, re-dated to when it became public."""
    row = screener._row(df, *names) if not df.empty else None
    if row is None:
        return pd.Series(dtype=float)
    pts = {}
    for label, v in row.items():
        end = _period_end(label)
        if end is not None and not np.isnan(v):
            pts[end + ANNUAL_DELAY] = float(v)
    return pd.Series(pts, dtype=float).sort_index()


def _yoy(s: pd.Series, lag_days: int = 300) -> pd.Series:
    """Growth vs the value about a year earlier, at each date of an irregular series."""
    if s.empty:
        return s
    prev = s.reindex(s.index - pd.Timedelta(days=lag_days), method="ffill")
    prev.index = s.index
    g = s / prev - 1
    return g.where(prev > 0)


def _quarterly_known(s: pd.Series) -> pd.Series:
    delay = np.where(s.index.month == 3, YEAR_END_QUARTER_DELAY, QUARTER_DELAY)
    out = s.copy()
    out.index = s.index + pd.to_timedelta(delay)
    return out


def point_in_time(hist: dict) -> dict[str, pd.Series]:
    """Each feature as a Series indexed by the date it became public."""
    c = chart_series(hist)
    page = hist["page"]
    f: dict[str, pd.Series] = {}
    empty = pd.Series(dtype=float)

    pe = c.get("pe", empty)
    f["fh_pe"] = pe
    if len(pe):
        med = pe.where(pe > 0).rolling("1095D", min_periods=20).median()
        f["fh_pe_rel"] = (pe / med).where(pe > 0)
    f["fh_pbv"] = c.get("pbv", empty)
    f["fh_ev_ebitda"] = c.get("ev_ebitda", empty)
    f["fh_mcap_sales"] = c.get("mcap_sales", empty)

    f["fh_eps_g"] = _yoy(c.get("eps_ttm", empty))
    f["fh_sales_g"] = _yoy(c.get("sales_ttm", empty))
    f["fh_ebitda_g"] = _yoy(c.get("ebitda_ttm", empty))
    eps, bv = c.get("eps_ttm", empty), c.get("book_value", empty)
    if len(eps) and len(bv):
        dates = eps.index.union(bv.index)
        e, b = eps.reindex(dates, method="ffill"), bv.reindex(dates, method="ffill")
        f["fh_roe"] = (100 * e / b).where(b > 0)

    qs = c.get("q_sales", empty)
    if len(qs):
        f["fh_q_sales_yoy"] = _quarterly_known((qs / qs.shift(4) - 1).where(qs.shift(4) > 0)).dropna()
    opm = c.get("q_opm", empty)
    if len(opm):
        f["fh_q_opm_chg"] = _quarterly_known(opm - opm.shift(4)).dropna()
    npm = c.get("q_npm", empty)
    if len(npm):
        f["fh_q_npm"] = _quarterly_known(npm)
        f["fh_loss_2q"] = _quarterly_known(((npm < 0) & (npm.shift(1) < 0)).astype(float))

    f["fh_roce"] = annual_series(page.get("ratio_table", pd.DataFrame()), "ROCE")
    bs, pl, cf = page["balance-sheet"], page["profit-loss"], page["cash-flow"]
    borrow = annual_series(bs, "Borrowings")
    equity = annual_series(bs, "Equity Capital").add(annual_series(bs, "Reserves"), fill_value=np.nan)
    if len(borrow) and len(equity):
        f["fh_de"] = (borrow / equity).where(equity > 0, 99.0).dropna()  # 99 = negative net worth
    op, interest = annual_series(pl, "Operating Profit"), annual_series(pl, "Interest")
    if len(op) and len(interest):
        f["fh_int_cov"] = (op / interest.where(interest > 0)).fillna(99.0).where(op.notna())
    f["fh_fcf"] = annual_series(cf, "Free Cash Flow")

    d = c.get("delivery", empty)
    if len(d):
        f["fh_deliv"] = d
        f["fh_deliv_avg"] = d.shift(1).rolling(6, min_periods=3).mean()
    # Needed to turn free cash flow into a yield on each date.
    ms, st = c.get("mcap_sales", empty), c.get("sales_ttm", empty)
    if len(ms) and len(st):
        f["_mcap"] = ms * st.reindex(ms.index, method="ffill")
    return {k: v.dropna() for k, v in f.items() if v is not None and len(v.dropna())}


# ---------------------------------------------------------------- panel

def attach(panel: pd.DataFrame, pit_by_symbol: dict[str, dict[str, pd.Series]]) -> pd.DataFrame:
    """Add the fh_* columns to a (date, symbol, ...) panel, as known on each date."""
    groups = dict({k: g for k, (g, _) in FEATURES.items()}, _mcap="weekly")
    parts = []
    for sym, rows in panel.groupby("symbol", sort=False):
        rows = rows.sort_values("date")
        out = pd.DataFrame(index=rows.index)
        pit = pit_by_symbol.get(sym, {})
        for name in list(FEATURES) + ["_mcap"]:
            s = pit.get(name)
            if s is None or s.empty:
                out[name] = np.nan
                continue
            right = pd.DataFrame({"date": s.index.astype("datetime64[ns]"), name: s.values}).sort_values("date")
            merged = pd.merge_asof(rows[["date"]].astype({"date": "datetime64[ns]"}), right, on="date",
                                   direction="backward", tolerance=STALE[groups[name]])
            out[name] = merged[name].to_numpy()
        parts.append(out)
    fh = pd.concat(parts).reindex(panel.index)
    fh["fh_fcf_yield"] = fh["fh_fcf"] / fh["_mcap"]
    fh["fh_deliv_rel"] = fh["fh_deliv"] - fh["fh_deliv_avg"]
    return pd.concat([panel, fh.drop(columns=["_mcap"])], axis=1)


# ---------------------------------------------------------------- dashboard rules, replayed

def _c(x):
    return np.clip(x, -1.0, 1.0)


def dashboard_scores(df: pd.DataFrame, financial: pd.Series) -> pd.DataFrame:
    """The dashboard's fundamentals, debt and delivery scores, from point-in-time figures.

    Mirrors screener.score_fundamentals / score_debt and research.score_delivery.
    Promoter and institutional holdings are left out (no long history)."""
    fin = financial.reindex(df.index).fillna(False).to_numpy(bool)
    nonfin = ~fin
    fund_parts = [
        _c((df["fh_roe"] - 15) / 12),
        _c((df["fh_roce"] - 15) / 12).where(nonfin),
        _c((df["fh_q_sales_yoy"] - 0.1) / 0.2),
        _c((df["fh_eps_g"] - 0.1) / 0.3),
        _c((35 - df["fh_pe"]) / 35).where(df["fh_pe"] > 0),
        _c(df["fh_fcf_yield"] / 0.04),
    ]
    fp = pd.concat(fund_parts, axis=1)
    n = fp.notna().sum(axis=1)
    out = pd.DataFrame(index=df.index)
    out["fund_score"] = _c(fp.mean(axis=1)).where(n >= 3)
    out["fund_conf"] = np.minimum(1.0, n / 8).where(n >= 3, 0.0)

    de, cov = df["fh_de"].where(nonfin), df["fh_int_cov"].where(nonfin)
    dp = pd.concat([_c((1.0 - de) / 1.0).where(de < 99, -1.0).where(de.notna()),
                    _c((cov - 3) / 5)], axis=1)
    dn = dp.notna().sum(axis=1)
    out["debt_score"] = _c(dp.mean(axis=1)).where(dn > 0)
    out["debt_conf"] = np.minimum(1.0, dn / 2)

    ref = df["fh_deliv_avg"].fillna(45.0)
    out["deliv_score"] = _c((df["fh_deliv"] - ref) / 20)
    out["deliv_conf"] = np.where(df["fh_deliv"].notna(), 0.7, 0.0)

    flags = ((df["fh_loss_2q"] == 1).astype(int) + (de > 2).astype(int)
             + ((cov < 1.5) & cov.notna()).astype(int))
    out["red_flags"] = flags
    return out


def nudged_probability(p: pd.Series, scores: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    """Apply the dashboard's log-odds nudges (combine.py) to model probabilities."""
    from .combine import DEFAULT_WEIGHTS, NUDGE, RED_FLAG_PENALTY
    w = weights or DEFAULT_WEIGHTS
    z = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    for src, key in (("fundamentals", "fund"), ("debt", "debt"), ("delivery", "deliv")):
        z = z + w[src] * scores[f"{key}_score"].fillna(0) * scores[f"{key}_conf"].fillna(0) * NUDGE
    z = z - RED_FLAG_PENALTY * scores["red_flags"]
    return 1 / (1 + np.exp(-z))
