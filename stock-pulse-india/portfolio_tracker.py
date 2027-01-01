"""Prices, trend signals and action levels for a list of holdings.

    python portfolio_tracker.py holdings.json OUTDIR [previous-market.json]

Writes the tracker page's three daily documents to OUTDIR: market.json (tracker/market),
history.json (tracker/history) and snapshot.json (snapshots/<its date>). With the
previous market.json, `changes` lists what is worth telling the owner.

The holdings file is PRIVATE and this repository is public: keep it outside the
repository. The tracker page's database holds the real copy.

holdings.json:
    {"stocks": [{"sym": "ITC", "qty": 1, "avg": 1.0, "stance": "core"}],
     "funds":  [{"key": "nippon-small", "code": 113177, "units": 1.0, "invested": 1.0}]}

`stance` is a judgement made by a person, not computed here:
    core    a business worth adding to, when the trend allows
    trade   hold for a specific reason; never average down
    exit    leave; use strength to get out
    diversifier   held for balance (gold, index)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
STRETCH = 1.25      # this far above the 200-day average counts as stretched
MAX_WEIGHT = 0.10   # largest share of the whole portfolio for one stock


def yahoo(ticker: str, years: int = 2) -> pd.DataFrame:
    """Daily prices, adjusted for splits but not dividends (so they match a broker's screen)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    for attempt in range(4):
        r = requests.get(url, params={"range": f"{years}y", "interval": "1d"}, timeout=30,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code == 200:
            break
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return parse_yahoo(r.json()["chart"]["result"][0])


def parse_yahoo(res: dict) -> pd.DataFrame:
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k.title(): q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True)
                      .tz_convert(IST).tz_localize(None).normalize())
    # Overnight, Yahoo can leave the latest close empty while its summary still has it.
    meta = res.get("meta", {})
    if len(df) and pd.isna(df["Close"].iloc[-1]) and meta.get("regularMarketPrice"):
        traded = datetime.fromtimestamp(meta["regularMarketTime"], IST).date()
        if traded == df.index[-1].date():
            df.iloc[-1, df.columns.get_loc("Close")] = meta["regularMarketPrice"]
    df = df.dropna(subset=["Close"])
    return df[~df.index.duplicated(keep="last")]


def fund_nav(code: int) -> tuple[str, pd.Series]:
    """Scheme name and NAV history (AMFI data, served by mfapi.in)."""
    for tries_left in (2, 1, 0):     # it often hangs, then answers at once when asked again
        try:
            r = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=20)
            r.raise_for_status()
            break
        except requests.RequestException:
            if not tries_left:
                raise
    j = r.json()
    s = pd.Series({pd.to_datetime(d["date"], format="%d-%m-%Y"): float(d["nav"]) for d in j["data"]})
    return j["meta"]["scheme_name"], s[s > 0].sort_index()


def parse_amfi(text: str, codes: set[int]) -> dict[int, pd.Series]:
    """NAVs of the wanted schemes in an AMFI report. Columns are found by name: their order varies."""
    rows, col = {}, None
    for line in text.splitlines():
        cells = [x.strip() for x in line.split(";")]
        if cells[0] == "Scheme Code":
            col = {name: n for n, name in enumerate(cells)}
        elif col and len(cells) == len(col) and cells[0].isdigit() and int(cells[0]) in codes:
            nav = pd.to_numeric(cells[col["Net Asset Value"]], errors="coerce")
            if nav > 0:     # "N.A." and 0 are not prices
                day = pd.to_datetime(cells[col["Date"]], format="%d-%b-%Y")
                rows.setdefault(int(cells[0]), {})[day] = float(nav)
    if col is None:
        raise ValueError("AMFI sent something other than its NAV report")
    return {code: pd.Series(navs).sort_index() for code, navs in rows.items()}


def amfi_navs(codes: set[int], since: pd.Timestamp) -> dict[int, pd.Series]:
    """Official NAVs from `since` (at most 60 days back) to today. mfapi.in can lag by days."""
    today = pd.Timestamp(datetime.now(IST).date())
    start = max(since, today - pd.Timedelta(days=60))
    weeks = [(d, min(d + pd.Timedelta(days=6), today)) for d in pd.date_range(start, today, freq="7D")]

    def fetch(week):    # the report covers every fund in India, so ask for a week at a time
        r = requests.get("https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx", timeout=60,
                         params={"frmdt": f"{week[0]:%d-%b-%Y}", "todt": f"{week[1]:%d-%b-%Y}"})
        r.raise_for_status()
        return parse_amfi(r.text, codes)
    with ThreadPoolExecutor(3) as pool:
        parts = list(pool.map(fetch, weeks))
    return {c: pd.concat([p[c] for p in parts if c in p]) for c in codes if any(c in p for p in parts)}


def add_recent(s: pd.Series, recent: pd.Series | None) -> pd.Series:
    """History with the official recent NAVs added; the official figure wins on a shared date."""
    return s if recent is None else recent.combine_first(s).sort_index()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = -d.clip(upper=0).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / down)).where(down > 0, 100)


def indicators(df: pd.DataFrame) -> dict:
    c = df["Close"]
    year = df.tail(250)
    last = float(c.iloc[-1])

    def back(n):
        return float(last / c.iloc[-1 - n] - 1) if len(c) > n else None

    return {
        "date": c.index[-1].strftime("%Y-%m-%d"), "close": last,
        "prev": float(c.iloc[-2]) if len(c) > 1 else last,
        "sma50": float(c.tail(50).mean()) if len(c) >= 50 else None,
        "sma200": float(c.tail(200).mean()) if len(c) >= 200 else None,
        "rsi": float(rsi(c).iloc[-1]) if len(c) >= 30 else None,
        "hi52": float(year["High"].max()), "lo52": float(year["Low"].min()),
        "lo20": float(df["Low"].iloc[-21:-1].min()),
        "r1m": back(21), "r3m": back(63), "r1y": back(248), "days": int(len(c)),
    }


def signal(i: dict, stance: str, weight: float = 0.0) -> dict:
    """Trend label, suggested action and price levels. Rules, not a forecast.

    check_portfolio_rules.py tests these ideas on past prices. Being far above
    the 200-day average did NOT predict falls, so size (`weight`, the share of the
    whole portfolio) is the only reason to trim a stock that is rising.
    """
    c, s50, s200 = i["close"], i["sma50"], i["sma200"]
    if s200 is None:
        trend = "new"
    elif c >= s200:
        trend = "up" if s50 >= s200 else "recovering"
    else:
        trend = "down" if s50 < s200 else "weakening"
    out = {"trend": trend, "action": "HOLD", "why": "", "buy": None, "sell": None, "stop": None}

    if stance == "exit":
        out.update(action="SELL", why="The case for owning it is weak whatever the chart does.")
        return out
    if stance == "diversifier":
        out["why"] = "Held for balance, so its share of the portfolio matters more than its trend."
        return out

    if trend == "new":
        out.update(buy=i["hi52"], stop=i["lo52"] * 0.98,
                   why="Listed too recently for a long-term trend. Add only on a new high.")
    elif stance == "trade":
        above = trend in ("up", "recovering")
        out.update(sell=None if above else s200,
                   stop=s200 * 0.97 if above else s50 if c > s50 else i["lo20"] * 0.98,
                   action="HOLD" if above else "REDUCE",
                   why="Above its 200-day average: let it run, don't add." if above
                   else "Below its 200-day average. Sell into rises towards it.")
    elif trend in ("up", "recovering"):
        stretched = c > STRETCH * s200
        dip = trend == "up" and c <= s50 * 1.01
        out.update(buy=max(s50, s200), stop=s50 * 0.97 if stretched else s200 * 0.97,
                   action="ADD ON DIP" if dip else "HOLD",
                   why=f"{c / s200 - 1:.0%} above its 200-day average: don't add, and follow it up with "
                       "a closer exit level." if stretched
                   else "Rising trend and back near its 50-day average." if dip
                   else "Above its 200-day average.")
    else:
        near_low = c <= i["lo52"] * 1.03
        out.update(action="REVIEW" if near_low else "WAIT", buy=s200 * 1.01, stop=i["lo52"] * 0.98,
                   why=("Close to its 52-week low" if near_low else "Below its 200-day average")
                   + ". Add only after it closes back above that average." if not near_low else
                   "Close to its 52-week low and below its 200-day average. Don't average down.")
    if weight > MAX_WEIGHT and out["action"] in ("HOLD", "ADD ON DIP"):
        out.update(action="TRIM", why=f"{weight:.1%} of everything you own, above the {MAX_WEIGHT:.0%} "
                                      "limit for one stock. " + out["why"])
    return out


def changes(old: dict | None, new: dict) -> list[str]:
    """What is worth telling the owner since the last run: new actions and levels crossed."""
    msgs = []
    for sym, n in new["stocks"].items():
        o = (old or {}).get("stocks", {}).get(sym)
        if not o or n["date"] <= o["date"]:     # nothing new, or a late price feed
            continue
        c, was = n["close"], o["close"]
        if o["action"] != n["action"]:
            msgs.append(f"{sym}: {o['action']} is now {n['action']} at {c:,.2f}. {n['why']}")
        if o["stop"] and was >= o["stop"] > c:
            msgs.append(f"{sym} closed at {c:,.2f}, below its exit level of {o['stop']:,.2f}.")
        if o["sell"] and was < o["sell"] <= c:
            msgs.append(f"{sym} closed at {c:,.2f}, reaching its sell level of {o['sell']:,.2f}.")
        if abs(c / n["prev"] - 1) >= 0.07:
            msgs.append(f"{sym} moved {c / n['prev'] - 1:+.1%} in a day, to {c:,.2f}.")
    return msgs


def growth(s: pd.Series, years: int) -> float | None:
    """Yearly return over the past `years`, or None if the history is shorter."""
    then = s.asof(s.index[-1] - pd.DateOffset(years=years))
    return None if pd.isna(then) else float((s.iloc[-1] / then) ** (1 / years) - 1)


def series(s: pd.Series, n: int = 250) -> dict:
    s = s.tail(n)
    return {"d": [x.strftime("%Y-%m-%d") for x in s.index], "c": [round(float(x), 4) for x in s]}


def attempt(fn, arg):
    """The result, or the exception, so one bad source can't lose the rest."""
    try:
        return fn(arg)
    except Exception as e:  # noqa: BLE001
        return e


def run(holdings: dict, stock_prices=yahoo, navs=fund_nav, recent_navs=amfi_navs) -> dict:
    out = {"at": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"), "stocks": {}, "funds": {},
           "history": {}, "failed": []}
    tickers = [h.get("ticker", h["sym"] + ".NS") for h in holdings["stocks"]] + ["^NSEI"]
    with ThreadPoolExecutor(4) as pool:
        got_stocks = list(pool.map(lambda t: attempt(stock_prices, t), tickers))
        got_funds = list(pool.map(lambda f: attempt(navs, f["code"]), holdings["funds"]))

    recent = {}
    last = [got[1].index[-1] for got in got_funds if not isinstance(got, Exception)]
    if last:
        recent = attempt(lambda since: recent_navs({f["code"] for f in holdings["funds"]}, since), min(last))
        if isinstance(recent, Exception):
            out["failed"].append(f"AMFI (fund prices may be old): {type(recent).__name__}: {recent}"[:200])
            recent = {}

    def need(x):
        if isinstance(x, Exception):
            raise x
        return x
    for h, got in zip(holdings["stocks"], got_stocks):
        try:
            df = need(got)
            out["stocks"][h["sym"]] = indicators(df)
            out["history"][h["sym"]] = series(df["Close"])
        except Exception as e:  # noqa: BLE001
            out["failed"].append(f"{h['sym']}: {type(e).__name__}: {e}"[:200])
    for f, got in zip(holdings["funds"], got_funds):
        try:
            name, s = need(got)
            s = add_recent(s, recent.get(f["code"]))
            peak = float(s.tail(250).max())
            out["funds"][f["key"]] = {
                "name": name, "date": s.index[-1].strftime("%Y-%m-%d"), "nav": float(s.iloc[-1]),
                "prev": float(s.iloc[-2]), "peak": peak, "drawdown": float(s.iloc[-1] / peak - 1),
                "r1y": growth(s, 1), "r3y": growth(s, 3),
            }
            out["history"][f["key"]] = series(s)
        except Exception as e:  # noqa: BLE001
            out["failed"].append(f"{f['key']}: {type(e).__name__}: {e}"[:200])
    total = (sum(h["qty"] * out["stocks"][h["sym"]]["close"] for h in holdings["stocks"]
                 if h["sym"] in out["stocks"])
             + sum(f["units"] * out["funds"][f["key"]]["nav"] for f in holdings["funds"]
                   if f["key"] in out["funds"]))
    for h in holdings["stocks"]:
        if h["sym"] in out["stocks"]:
            i = out["stocks"][h["sym"]]
            i.update(signal(i, h.get("stance", "core"), h["qty"] * i["close"] / total))
    out["total"] = total
    try:
        out["history"]["NIFTY"] = series(need(got_stocks[-1])["Close"])
    except Exception as e:  # noqa: BLE001
        out["failed"].append(f"NIFTY: {type(e).__name__}: {e}"[:200])
    return out


def snapshot(holdings: dict, m: dict) -> dict:
    """One line of the daily log. A holding whose price failed counts at its cost."""
    def value(h, table, key, field, units, cost):
        got = table.get(h[key])
        return got[field] * h[units] if got else cost
    stocks = sum(value(h, m["stocks"], "sym", "close", "qty", h["qty"] * h["avg"]) for h in holdings["stocks"])
    funds = sum(value(f, m["funds"], "key", "nav", "units", f["invested"]) for f in holdings["funds"])
    return {"date": max(s["date"] for s in m["stocks"].values()), "total": round(stocks + funds, 2),
            "stocks": round(stocks, 2), "funds": round(funds, 2),
            "invested": round(sum(h["qty"] * h["avg"] for h in holdings["stocks"])
                              + sum(f["invested"] for f in holdings["funds"]), 2),
            "nifty": m["history"].get("NIFTY", {"c": [0]})["c"][-1], "changes": m.get("changes", []),
            "actions": {k: s["action"] for k, s in m["stocks"].items()}, "failed": m["failed"]}


if __name__ == "__main__":
    with open(sys.argv[1]) as fh:
        holdings = json.load(fh)
    result = run(holdings)
    before = None
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as fh:
            before = json.load(fh)
    result["changes"] = changes(before, result)
    snap = snapshot(holdings, result)
    docs = {"history": result.pop("history"), "market": result, "snapshot": snap}
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, doc in docs.items():
        (out / f"{name}.json").write_text(json.dumps(doc, allow_nan=False, separators=(",", ":")))
    for sym, s in result["stocks"].items():
        print(f"{sym:11} {s['date']} {s['close']:>10.2f} {s['trend']:<10} {s['action']:<8} {s['why']}")
    for k, f in result["funds"].items():
        print(f"{k:14} {f['date']} {f['nav']:>10.4f} {f['drawdown']:+.1%} from 1y peak  {f['name']}")
    print(f"SNAPSHOT snapshots/{snap['date']}")
    print(f"TOTAL {result['total']:,.0f}")
    print("CHANGES:", *(result["changes"] or ["none"]), sep="\n  ")
    if result["failed"]:
        print("FAILED:", *result["failed"], sep="\n  ")
        sys.exit(1)
