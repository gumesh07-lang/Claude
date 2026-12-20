"""Company figures from Screener.in (public company pages, no login needed).

Fuller and more current for Indian companies than Yahoo: quarterly results,
balance sheet, cash flow and quarter-by-quarter shareholding. Amounts are in
₹ crore as Screener shows them.
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from .research import UA, SourceResult, _clip

BASE = "https://www.screener.in/company/{sym}/{view}"
SECTIONS = ["quarters", "profit-loss", "balance-sheet", "cash-flow", "shareholding"]


def _clean(cell: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>|&nbsp;", " ", cell)).strip()


def to_number(text) -> float:
    """'1,23,456' -> 123456.0, '+47%' -> 47.0, '' -> nan."""
    if text is None:
        return np.nan
    t = str(text).replace(",", "").replace("%", "").replace("₹", "").strip()
    try:
        return float(t)
    except ValueError:
        return np.nan


def parse_section(html: str, section: str) -> pd.DataFrame:
    """First table of a <section id=...> as numbers: rows = labels, columns = periods."""
    m = re.search(rf'<section[^>]*id="{section}".*?</section>', html, re.S)
    if not m:
        return pd.DataFrame()
    t = re.search(r"<table.*?</table>", m.group(0), re.S)
    if not t:
        return pd.DataFrame()
    rows = [[_clean(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)]
            for r in re.findall(r"<tr[^>]*>(.*?)</tr>", t.group(0), re.S)]
    rows = [r for r in rows if r]
    if len(rows) < 2:
        return pd.DataFrame()
    header, body = rows[0][1:], rows[1:]
    data = {}
    for r in body:
        label = r[0].rstrip(" +").strip()
        if label and len(r) - 1 == len(header):
            data[label] = [to_number(x) for x in r[1:]]
    return pd.DataFrame(data, index=header).T


def parse_top_ratios(html: str) -> dict[str, float]:
    pairs = re.findall(r'<span class="name">\s*([^<]+?)\s*</span>.*?<span class="number">([^<]*)</span>',
                       html, re.S)
    out = {}
    for name, val in pairs:
        out.setdefault(name.strip(), to_number(val))
    return out


def parse_page(html: str) -> dict:
    page = {"ratios": parse_top_ratios(html)}
    for s in SECTIONS:
        page[s] = parse_section(html, s)
    return page


def fetch(symbol: str, session=None) -> dict | None:
    """Consolidated figures, or standalone ones when a company doesn't report consolidated."""
    import requests
    s = session or requests
    for view in ("consolidated/", ""):
        try:
            r = s.get(BASE.format(sym=symbol.replace("&", "%26"), view=view), headers=UA, timeout=15)
        except Exception:  # noqa: BLE001
            return None
        if r.status_code == 429:
            time.sleep(5)
            r = s.get(BASE.format(sym=symbol.replace("&", "%26"), view=view), headers=UA, timeout=15)
        if r.status_code != 200:
            continue
        page = parse_page(r.text)
        if not page["quarters"].empty and page["quarters"].notna().sum().sum() > 10:
            page["view"] = "consolidated" if view else "standalone"
            return page
    return None


def _row(df: pd.DataFrame, *names: str) -> pd.Series | None:
    for n in names:
        for label in df.index:
            if label.lower().startswith(n.lower()):
                return df.loc[label].dropna()
    return None


def _yoy(series: pd.Series | None) -> float | None:
    """Latest quarter against the same quarter a year earlier."""
    if series is None or len(series) < 5:
        return None
    now, then = series.iloc[-1], series.iloc[-5]
    if then is None or np.isnan(then) or then <= 0:
        return None
    return float(now / then - 1)


def _change(series: pd.Series | None, periods: int = 4) -> float | None:
    if series is None or len(series) <= periods:
        return None
    return float(series.iloc[-1] - series.iloc[-1 - periods])


FINANCIAL_SECTORS = {"Banks", "Financials", "Insurance"}


def score_fundamentals(page: dict, sector: str = "") -> SourceResult:
    ratios, q, pl, cf, sh = (page["ratios"], page["quarters"], page["profit-loss"],
                             page["cash-flow"], page["shareholding"])
    parts, d, flags = [], {"Source": f"Screener.in ({page.get('view', 'consolidated')})"}, []

    keys = [("ROE", "Return on equity")]
    if sector not in FINANCIAL_SECTORS:  # ROCE isn't meaningful for lenders
        keys.append(("ROCE", "Return on capital employed"))
    for key, label in keys:
        v = ratios.get(key)
        if v is not None and not np.isnan(v):
            d[label] = f"{v:.1f}%"
            parts.append(_clip((v - 15) / 12))
    if not q.empty:
        sales_yoy = _yoy(_row(q, "Sales", "Revenue"))
        profit_yoy = _yoy(_row(q, "Net Profit"))
        if sales_yoy is not None:
            d["Quarterly sales vs a year ago"] = f"{sales_yoy:+.0%}"
            parts.append(_clip((sales_yoy - 0.1) / 0.2))
        if profit_yoy is not None:
            d["Quarterly profit vs a year ago"] = f"{profit_yoy:+.0%}"
            parts.append(_clip((profit_yoy - 0.1) / 0.3))
        np_row = _row(q, "Net Profit")
        if np_row is not None and len(np_row) >= 2 and (np_row.iloc[-2:] < 0).all():
            flags.append("Losses in the last two quarters")
        opm = _row(q, "OPM", "Financing Margin")
        if opm is not None and len(opm):
            d["Operating margin (latest quarter)"] = f"{opm.iloc[-1]:.0f}%"
    pe = ratios.get("Stock P/E")
    if pe is not None and not np.isnan(pe) and pe > 0:
        d["P/E"] = f"{pe:.1f}"
        parts.append(_clip((35 - pe) / 35))
    mcap = ratios.get("Market Cap")
    fcf = _row(cf, "Free Cash Flow") if not cf.empty else None
    if fcf is not None and len(fcf) and mcap and not np.isnan(mcap):
        y = fcf.iloc[-1] / mcap
        d["Free cash flow yield"] = f"{y:.1%}"
        parts.append(_clip(y / 0.04))
    if not sh.empty:
        prom = _row(sh, "Promoters")
        if prom is not None and len(prom):
            d["Promoter holding"] = f"{prom.iloc[-1]:.1f}%"
            parts.append(_clip((prom.iloc[-1] - 35) / 30))
            ch = _change(prom)
            if ch is not None:
                d["Promoter holding, 1-year change"] = f"{ch:+.1f} pts"
                parts.append(_clip(ch / 2))
                if ch <= -3:
                    flags.append(f"Promoters cut their stake by {-ch:.1f} points in a year")
        inst = [_row(sh, "FIIs"), _row(sh, "DIIs")]
        inst_ch = [_change(s) for s in inst]
        if all(c is not None for c in inst_ch):
            tot = sum(inst_ch)
            d["Institutions (FII + DII), 1-year change"] = f"{tot:+.1f} pts"
            parts.append(_clip(tot / 3) * 0.5)
    if len(parts) < 3:
        return SourceResult("fundamentals", details=d, error="Too few figures on Screener.in")
    return SourceResult("fundamentals", score=_clip(float(np.mean(parts))),
                        confidence=min(1.0, len(parts) / 8), red_flags=flags, details=d)


def score_debt(page: dict, sector: str = "") -> SourceResult:
    if sector in FINANCIAL_SECTORS:
        return SourceResult("debt", details={"Note": "Debt ratios are not meaningful for lenders"},
                            error="Not applicable for financial companies")
    bs, pl = page["balance-sheet"], page["profit-loss"]
    parts, d, flags = [], {"Source": "Screener.in"}, []
    if not bs.empty:
        borrow, eq, res = _row(bs, "Borrowings"), _row(bs, "Equity Capital"), _row(bs, "Reserves")
        if borrow is not None and eq is not None and res is not None and len(borrow) and len(res):
            equity = eq.iloc[-1] + res.iloc[-1]
            if equity > 0:
                de = borrow.iloc[-1] / equity
                d["Debt to equity"] = f"{de:.2f}"
                parts.append(_clip((1.0 - de) / 1.0))
                if de > 2:
                    flags.append(f"High debt (debt/equity {de:.1f})")
            else:
                flags.append("Negative net worth")
                parts.append(-1.0)
    if not pl.empty:
        op, interest = _row(pl, "Operating Profit"), _row(pl, "Interest")
        if op is not None and interest is not None and len(op) and len(interest):
            if interest.iloc[-1] > 0:
                cover = op.iloc[-1] / interest.iloc[-1]
                d["Interest coverage"] = f"{cover:.1f}x"
                parts.append(_clip((cover - 3) / 5))
                if cover < 1.5:
                    flags.append(f"Weak interest coverage ({cover:.1f}x)")
            else:
                d["Interest coverage"] = "no interest cost"
                parts.append(1.0)
    if not parts:
        return SourceResult("debt", details=d, error="No debt figures on Screener.in")
    return SourceResult("debt", score=_clip(float(np.mean(parts))),
                        confidence=min(1.0, len(parts) / 2), red_flags=flags, details=d)
