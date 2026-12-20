"""Deeper research on the shortlisted stocks.

Each source returns a SourceResult with:
  score       -1 (bearish) .. +1 (bullish)
  confidence   0 (no data)  .. 1 (plenty of good data)
  red_flags    warning signs that pull the probability down
  details      numbers/headlines shown on the deep-dive page

Fetchers never raise: if a site blocks us or has no data, the source comes back
with confidence 0 and simply does not move the probability.
"""
from __future__ import annotations

import logging
import re
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

import numpy as np

log = logging.getLogger(__name__)

SOURCES = ["technical", "fundamentals", "debt", "analysts", "delivery", "filings", "news", "forums"]
SOURCE_LABELS = {
    "technical": "Price & volume model", "fundamentals": "Company figures",
    "debt": "Debt & equity", "analysts": "Analyst targets", "delivery": "NSE delivery %",
    "filings": "Company filings", "news": "News", "forums": "Forums (Reddit)",
}
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept-Language": "en-IN,en;q=0.9"}
REDDIT_SUBS = ["IndianStockMarket", "IndiaInvestments", "DalalStreetTalks", "StockMarketIndia"]


@dataclass
class SourceResult:
    source: str
    score: float = 0.0
    confidence: float = 0.0
    red_flags: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)
    error: str | None = None


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(np.clip(x, lo, hi))


def _num(d: dict, key: str) -> float | None:
    v = d.get(key)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


# --------------------------------------------------------------------------
# Text sentiment (finance-tuned word lists; fast and transparent)
# --------------------------------------------------------------------------
POSITIVE = {
    "surge", "surges", "soar", "soars", "rally", "rallies", "jump", "jumps", "gain", "gains",
    "beat", "beats", "record", "upgrade", "upgraded", "outperform", "buy", "bullish", "strong",
    "growth", "profit", "profits", "order", "orders", "win", "wins", "bags", "secures",
    "expansion", "approval", "approved", "dividend", "bonus", "buyback", "breakout", "high",
    "highs", "rises", "rise", "up", "boost", "robust", "upside", "multibagger", "accumulate",
    "partnership", "acquisition", "launch", "target", "raises", "hike",
}
NEGATIVE = {
    "fall", "falls", "plunge", "plunges", "crash", "crashes", "slump", "drop", "drops", "loss",
    "losses", "miss", "misses", "downgrade", "downgraded", "underperform", "sell", "bearish",
    "weak", "decline", "declines", "cut", "cuts", "lower", "low", "lows", "slips", "tumbles",
    "concern", "concerns", "warning", "probe", "penalty", "fine", "lawsuit", "default",
    "delay", "resigns", "resignation", "exit", "dumps", "overvalued", "bubble", "avoid",
}
RED_FLAG_PATTERNS = {
    "Fraud / scam allegation": r"\b(fraud|scam|siphon|forensic audit|accounting irregularit)",
    "Regulator or agency investigation": r"\b(sebi (order|probe|notice|bans?)|ed raid|cbi|income tax raid|investigation|show[- ]cause)",
    "Promoter share pledging": r"\bpledg(e|ed|ing)\b",
    "Debt stress / default": r"\b(default(s|ed)?|insolvency|nclt|debt restructuring|rating downgrade|downgrades? rating)",
    "Auditor or key-person exit": r"\b(auditor (resigns|quits|exit)|cfo resigns|ceo resigns|md resigns)",
    "Short-seller report": r"\b(short[- ]seller|hindenburg)",
}


def text_sentiment(texts: list[str]) -> tuple[float, list[str]]:
    """Average lexicon sentiment in -1..1 and the red flags found in the texts."""
    scores, flags = [], set()
    for t in texts:
        low = t.lower()
        words = re.findall(r"[a-z]+", low)
        pos = sum(w in POSITIVE for w in words)
        neg = sum(w in NEGATIVE for w in words)
        if pos or neg:
            scores.append((pos - neg) / (pos + neg))
        for name, pat in RED_FLAG_PATTERNS.items():
            if re.search(pat, low):
                flags.add(name)
    return (float(np.mean(scores)) if scores else 0.0), sorted(flags)


# --------------------------------------------------------------------------
# Scoring functions (pure: take raw numbers, return SourceResult)
# --------------------------------------------------------------------------
def score_fundamentals(info: dict) -> SourceResult:
    parts, d = [], {}
    roe = _num(info, "returnOnEquity")
    if roe is not None:
        d["Return on equity"] = f"{roe:.1%}"
        parts.append(_clip((roe - 0.12) / 0.12))
    for key, label, mid, span in [("profitMargins", "Net margin", 0.08, 0.10),
                                  ("operatingMargins", "Operating margin", 0.14, 0.12)]:
        v = _num(info, key)
        if v is not None:
            d[label] = f"{v:.1%}"
            parts.append(_clip((v - mid) / span))
    for key, label in [("revenueGrowth", "Revenue growth"), ("earningsGrowth", "Earnings growth")]:
        v = _num(info, key)
        if v is not None:
            d[label] = f"{v:.1%}"
            parts.append(_clip((v - 0.08) / 0.2))
    fcf, mcap = _num(info, "freeCashflow"), _num(info, "marketCap")
    if fcf is not None and mcap:
        y = fcf / mcap
        d["Free cash flow yield"] = f"{y:.1%}"
        parts.append(_clip(y / 0.04))
    pe = _num(info, "trailingPE") or _num(info, "forwardPE")
    if pe is not None and pe > 0:
        d["P/E"] = f"{pe:.1f}"
        parts.append(_clip((35 - pe) / 35))  # rich valuations count against
    pb = _num(info, "priceToBook")
    if pb is not None:
        d["Price/book"] = f"{pb:.1f}"
    prom = _num(info, "heldPercentInsiders")
    if prom is not None:
        d["Promoter/insider holding"] = f"{prom:.1%}"
        parts.append(_clip((prom - 0.35) / 0.3))
    inst = _num(info, "heldPercentInstitutions")
    if inst is not None:
        d["Institutional holding"] = f"{inst:.1%}"
        parts.append(_clip((inst - 0.2) / 0.25) * 0.5)
    flags = []
    if roe is not None and roe < 0:
        flags.append("Loss-making (negative return on equity)")
    if not parts:
        return SourceResult("fundamentals", details=d, error="No company figures")
    return SourceResult("fundamentals", score=_clip(float(np.mean(parts))),
                        confidence=min(1.0, len(parts) / 7), red_flags=flags, details=d)


def score_debt(info: dict, interest_coverage: float | None = None, sector: str = "") -> SourceResult:
    if sector in {"Banks", "Financials", "Insurance"}:
        return SourceResult("debt", details={"Note": "Debt ratios are not meaningful for lenders"},
                            error="Not applicable for financial companies")
    parts, d, flags = [], {}, []
    de = _num(info, "debtToEquity")
    if de is not None:
        de = de / 100 if de > 5 else de  # Yahoo reports it as a percentage
        d["Debt to equity"] = f"{de:.2f}"
        parts.append(_clip((1.0 - de) / 1.0))
        if de > 2:
            flags.append(f"High debt (debt/equity {de:.1f})")
    if interest_coverage is not None:
        d["Interest coverage"] = f"{interest_coverage:.1f}x"
        parts.append(_clip((interest_coverage - 3) / 5))
        if interest_coverage < 1.5:
            flags.append(f"Weak interest coverage ({interest_coverage:.1f}x)")
    cr = _num(info, "currentRatio")
    if cr is not None:
        d["Current ratio"] = f"{cr:.2f}"
        parts.append(_clip((cr - 1.2) / 0.8))
    if not parts:
        return SourceResult("debt", details=d, error="No debt figures")
    return SourceResult("debt", score=_clip(float(np.mean(parts))),
                        confidence=min(1.0, len(parts) / 3), red_flags=flags, details=d)


def score_analysts(info: dict) -> SourceResult:
    price = _num(info, "currentPrice") or _num(info, "regularMarketPrice")
    target = _num(info, "targetMeanPrice")
    n = _num(info, "numberOfAnalystOpinions") or 0
    rec = _num(info, "recommendationMean")  # 1 = strong buy .. 5 = sell
    parts, d = [], {}
    if price and target:
        up = target / price - 1
        d["Mean target"] = f"₹{target:,.0f} ({up:+.1%})"
        parts.append(_clip(up / 0.2))
    if rec is not None:
        d["Consensus (1 buy - 5 sell)"] = f"{rec:.1f}"
        parts.append(_clip((3 - rec) / 1.5))
    d["Analysts"] = int(n)
    if not parts or n == 0:
        return SourceResult("analysts", details=d, error="No analyst coverage")
    return SourceResult("analysts", score=_clip(float(np.mean(parts))),
                        confidence=min(1.0, n / 10), details=d)


def score_delivery(today_pct: float | None, avg_pct: float | None = None) -> SourceResult:
    """High delivery % (shares actually taken home, not intraday flips) = conviction."""
    if today_pct is None:
        return SourceResult("delivery", error="No delivery data")
    d = {"Delivery % (latest)": f"{today_pct:.1f}%"}
    ref = avg_pct if avg_pct else 45.0
    if avg_pct:
        d["Delivery % (average)"] = f"{avg_pct:.1f}%"
    return SourceResult("delivery", score=_clip((today_pct - ref) / 20), confidence=0.7, details=d)


def score_filings(titles: list[str]) -> SourceResult:
    if not titles:
        return SourceResult("filings", details={"Recent filings": 0}, error="No recent filings")
    s, flags = text_sentiment(titles)
    positive_events = r"(order|contract|award|acquisition|bonus|buyback|dividend|split|capacity|approval)"
    bonus = sum(bool(re.search(positive_events, t.lower())) for t in titles)
    score = _clip(s * 0.6 + min(bonus, 3) * 0.15)
    return SourceResult("filings", score=score, confidence=min(1.0, len(titles) / 5),
                        red_flags=flags, details={"Recent filings": len(titles),
                                                  "headlines": titles[:10]})


def score_news(headlines: list[str]) -> SourceResult:
    if not headlines:
        return SourceResult("news", details={"Articles (7 days)": 0}, error="No recent news")
    s, flags = text_sentiment(headlines)
    buzz = min(1.0, len(headlines) / 15)
    return SourceResult("news", score=_clip(s), confidence=0.3 + 0.6 * buzz, red_flags=flags,
                        details={"Articles (7 days)": len(headlines), "headlines": headlines[:12]})


# Forum slang: whole phrases decide the tone better than single words ("down target").
FORUM_BULL = re.compile(
    r"upper circuit|\buc\b|break ?out|buy on dips?|accumulat|add(?:ing)? more|going up|will (?:fly|rocket|zoom|touch)|"
    r"rocket|multibagger|boom|bull run|strong (?:buy|results|order|growth)|good (?:results|news|numbers)|"
    r"up ?side|re-?rating|undervalued|hold (?:tight|strong)|long (?:term )?(?:buy|position)|all.?time high|new high",
    re.I)
FORUM_BEAR = re.compile(
    r"lower circuit|\blc\b|down ?target|sell on rise|\bshort(?:s|ing)?\b|book (?:profit|loss)|\bexit\b|"
    r"\btrap|dabba|cold storage|crash|fall(?:ing|s)?\b|\bfell\b|\bdown\b|below|stop ?loss hit|overvalued|"
    r"no (?:chance|hope|movement)|not moving|frustrat|underperform|scam|operator|dump|bear|weak|loss(?:es)?\b|avoid",
    re.I)
FORUM_IGNORE = {"target", "high", "highs", "low", "lows", "up", "record", "order", "orders"}


def forum_sentiment(posts: list[str]) -> float:
    """-1..1 tone of forum posts: phrase lists count double, ambiguous words are ignored."""
    scores = []
    for t in posts:
        words = re.findall(r"[a-z]+", t.lower())
        pos = sum(w in POSITIVE and w not in FORUM_IGNORE for w in words) + 2 * len(FORUM_BULL.findall(t))
        neg = sum(w in NEGATIVE and w not in FORUM_IGNORE for w in words) + 2 * len(FORUM_BEAR.findall(t))
        if pos or neg:
            scores.append((pos - neg) / (pos + neg))
    return float(np.mean(scores)) if scores else 0.0


def score_forums(posts: list[str], extra: dict | None = None) -> SourceResult:
    """Sentiment of recent forum posts. Anonymous posts are noisy, so confidence
    is capped below news, and claims in them (e.g. "fraud!") are not treated as
    warning signs: those come only from news and company filings."""
    details = dict(extra or {})
    details["Posts used (7 days)"] = len(posts)
    if not posts:
        return SourceResult("forums", details=details, error="No recent forum posts")
    s = forum_sentiment(posts)
    buzz = min(1.0, len(posts) / 10)
    details["headlines"] = [p[:200] for p in posts[:10]]
    return SourceResult("forums", score=_clip(s), confidence=0.2 + 0.4 * buzz, details=details)


# --------------------------------------------------------------------------
# Live fetchers
# --------------------------------------------------------------------------
def _yahoo(symbol: str, exchange: str) -> tuple[dict, float | None]:
    import yfinance as yf

    from .universe import yahoo_ticker
    t = yf.Ticker(yahoo_ticker(symbol, exchange))
    info = t.info or {}
    cover = None
    try:
        inc = t.income_stmt
        ebit = inc.loc["EBIT"].iloc[0]
        interest = abs(inc.loc["Interest Expense"].iloc[0])
        if interest:
            cover = float(ebit / interest)
    except Exception:  # noqa: BLE001 - optional field
        pass
    return info, cover


class NSESession:
    """NSE's JSON API needs browser-like headers and cookies from the home page."""

    def __init__(self):
        import requests
        self.s = requests.Session()
        self.s.headers.update(UA | {"Referer": "https://www.nseindia.com/"})
        self.ready = False

    def get(self, path: str, **params):
        if not self.ready:
            self.s.get("https://www.nseindia.com", timeout=10)
            self.ready = True
        r = self.s.get(f"https://www.nseindia.com/api/{path}", params=params, timeout=10)
        r.raise_for_status()
        time.sleep(0.4)  # be polite; NSE blocks rapid-fire requests
        return r.json()


def fetch_delivery_table(days: int = 10, lookback: int = 25):
    """NSE's daily security-wise delivery file: one download covers every stock.

    Returns a DataFrame indexed by symbol with columns latest (latest day's
    delivery %) and average (mean over the earlier days), or None if NSE's
    archive can't be reached. The per-stock quote API is blocked for scripts;
    this archive is not.
    """
    import io

    import pandas as pd
    import requests

    frames, d = [], datetime.now()
    for _ in range(lookback):
        if len(frames) >= days:
            break
        d -= timedelta(days=1)
        if d.weekday() >= 5:
            continue
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d:%d%m%Y}.csv"
        try:
            r = requests.get(url, headers=UA, timeout=15)
            if r.status_code != 200 or len(r.content) < 1000:
                continue  # market holiday or not published yet
            df = pd.read_csv(io.BytesIO(r.content))
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
            df["DELIV_PER"] = pd.to_numeric(df["DELIV_PER"], errors="coerce")
            frames.append(df.assign(day=d.date())[["SYMBOL", "day", "DELIV_PER"]])
        except Exception:  # noqa: BLE001
            continue
    if not frames:
        return None
    allx = pd.concat(frames)
    allx["SYMBOL"] = allx["SYMBOL"].astype(str).str.strip()
    latest_day = allx["day"].max()
    latest = allx[allx["day"] == latest_day].set_index("SYMBOL")["DELIV_PER"]
    average = allx[allx["day"] < latest_day].groupby("SYMBOL")["DELIV_PER"].mean()
    return pd.DataFrame({"latest": latest, "average": average})


def fetch_delivery(table, symbol: str) -> SourceResult:
    if table is None:
        return SourceResult("delivery", error="NSE delivery archive unreachable")
    if symbol not in table.index or np.isnan(table.loc[symbol, "latest"]):
        return SourceResult("delivery", error="Not in NSE delivery data")
    row = table.loc[symbol]
    avg = None if np.isnan(row["average"]) else float(row["average"])
    return score_delivery(float(row["latest"]), avg)


def fetch_filings(nse: NSESession, symbol: str, days: int = 30) -> SourceResult:
    try:
        frm = (datetime.now() - timedelta(days=days)).strftime("%d-%m-%Y")
        to = datetime.now().strftime("%d-%m-%Y")
        j = nse.get("corporate-announcements", index="equities", symbol=symbol,
                    from_date=frm, to_date=to)
        items = j if isinstance(j, list) else j.get("data", [])
        titles = [f"{x.get('desc', '')}: {x.get('attchmntText', '')}".strip(": ") for x in items]
        return score_filings([t for t in titles if t])
    except Exception as e:  # noqa: BLE001
        return SourceResult("filings", error=f"NSE: {e.__class__.__name__}")


def fetch_news(company: str, symbol: str) -> SourceResult:
    try:
        import feedparser
        import requests
        q = quote_plus(f'"{company}" OR "{symbol}" share when:7d')
        url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
        feed = feedparser.parse(requests.get(url, headers=UA, timeout=10).content)
        return score_news([e.title for e in feed.entries])
    except Exception as e:  # noqa: BLE001
        return SourceResult("news", error=f"Google News: {e.__class__.__name__}")


_reddit_token: dict = {}


def _reddit_auth() -> str | None:
    """App-only OAuth token from Reddit's free API (needs REDDIT_CLIENT_ID and
    REDDIT_CLIENT_SECRET). Reddit refuses scripts that don't log in."""
    import os

    import requests
    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        return None
    if _reddit_token.get("expires", 0) > time.time() + 60:
        return _reddit_token["value"]
    r = requests.post("https://www.reddit.com/api/v1/access_token",
                      auth=(cid, secret), data={"grant_type": "client_credentials"},
                      headers={"User-Agent": REDDIT_UA}, timeout=15)
    r.raise_for_status()
    j = r.json()
    _reddit_token.update(value=j["access_token"], expires=time.time() + j.get("expires_in", 3600))
    return _reddit_token["value"]


REDDIT_UA = "windows:stock-pulse-india:1.1 (personal research dashboard)"


def reddit_posts(company: str, symbol: str) -> tuple[list[str] | None, str | None]:
    """Posts from the last 7 days, or (None, reason) when Reddit can't be used."""
    import requests
    try:
        token = _reddit_auth()
    except Exception as e:  # noqa: BLE001
        return None, f"login failed ({e.__class__.__name__})"
    if not token:
        return None, "needs free API keys (see README)"
    posts, errors = [], 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    first_word = company.split()[0]
    for sub in REDDIT_SUBS:
        try:
            r = requests.get(f"https://oauth.reddit.com/r/{sub}/search",
                             params={"q": f"{symbol} OR \"{first_word}\"", "restrict_sr": 1,
                                     "sort": "new", "t": "week", "limit": 25, "raw_json": 1},
                             headers={"User-Agent": REDDIT_UA, "Authorization": f"bearer {token}"},
                             timeout=10)
            r.raise_for_status()
            for c in r.json()["data"]["children"]:
                p = c["data"]
                if datetime.fromtimestamp(p["created_utc"], timezone.utc) >= cutoff:
                    posts.append(f"{p['title']} {p.get('selftext', '')[:300]}")
            time.sleep(0.6)
        except Exception:  # noqa: BLE001
            errors += 1
    if errors == len(REDDIT_SUBS):
        return None, "unreachable"
    return posts, None


def fetch_forums(company: str, symbol: str) -> SourceResult:
    """Moneycontrol message board plus Reddit (when keys are set), combined."""
    from . import moneycontrol

    posts, details, problems = [], {}, []
    mc = None
    try:
        mc = moneycontrol.fetch(symbol)
        if mc is None:
            problems.append("Moneycontrol: no forum for this stock")
    except Exception as e:  # noqa: BLE001
        problems.append(f"Moneycontrol: {e.__class__.__name__}")
    if mc:
        posts += mc["posts"]
        details["Moneycontrol posts (7 days)"] = f"{len(mc['posts'])} used, {mc['spam']} tip-group ads ignored"
        topic = mc.get("topic") or {}
        if topic.get("Followers"):
            details["Moneycontrol followers"] = f"{int(topic['Followers']):,}"
        if topic.get("Technical_Rating"):
            details["Moneycontrol technical rating"] = topic["Technical_Rating"]
        sm = mc.get("sentimeter")
        if sm:
            details["Moneycontrol vote (not scored: vote count unknown)"] = (
                f"buy {sm.get('buy_perc', 0)}% · sell {sm.get('sell_per', 0)}% · hold {sm.get('hold_per', 0)}%")
        if mc.get("summary"):
            details["Moneycontrol AI summary of the discussion"] = mc["summary"][:600] + (
                "…" if len(mc["summary"]) > 600 else "")
    rp, why = reddit_posts(company, symbol)
    if rp is not None:
        posts += rp
        details["Reddit posts (7 days)"] = len(rp)
    else:
        problems.append(f"Reddit: {why}")
    if problems:
        details["Not available"] = "; ".join(problems)
    if mc is None and rp is None:
        return SourceResult("forums", details=details, error="; ".join(problems))
    return score_forums(posts, details)


def research_live(symbol: str, company: str, sector: str, exchange: str = "NSE",
                  nse: NSESession | None = None, delivery_table=None) -> dict[str, SourceResult]:
    from . import screener

    out: dict[str, SourceResult] = {}
    try:
        info, cover = _yahoo(symbol, exchange)
        out["fundamentals"] = score_fundamentals(info)
        out["debt"] = score_debt(info, cover, sector)
        out["analysts"] = score_analysts(info)
    except Exception as e:  # noqa: BLE001
        for s in ("fundamentals", "debt", "analysts"):
            out[s] = SourceResult(s, error=f"Yahoo: {e.__class__.__name__}")
    # Screener.in is fuller and more current for Indian companies: prefer it where it works.
    try:
        page = screener.fetch(symbol)
    except Exception:  # noqa: BLE001
        page = None
    if page:
        f, dbt = screener.score_fundamentals(page, sector), screener.score_debt(page, sector)
        if f.confidence > 0:
            out["fundamentals"] = f
        if dbt.confidence > 0 or sector in {"Banks", "Financials", "Insurance"}:
            out["debt"] = dbt
    nse = nse or NSESession()
    out["delivery"] = fetch_delivery(delivery_table, symbol)
    out["filings"] = fetch_filings(nse, symbol)
    out["news"] = fetch_news(company, symbol)
    out["forums"] = fetch_forums(company, symbol)
    return out


# --------------------------------------------------------------------------
# Demo research (made-up, deterministic per symbol)
# --------------------------------------------------------------------------
_DEMO_POS = ["{c} bags large order worth ₹1,200 crore", "{c} shares surge to record high on strong Q3",
             "Brokerage upgrades {c} to buy, raises target", "{c} announces buyback and dividend"]
_DEMO_NEG = ["{c} shares fall after weak quarterly results", "Analysts cut {c} target on margin concerns",
             "{c} slips as volumes drop", "{c} faces delay in project approval"]
_DEMO_FLAG = ["SEBI probe into {c} trading pattern", "Promoter of {c} pledged more shares"]


def research_demo(symbol: str, company: str, sector: str, **_) -> dict[str, SourceResult]:
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    info = {
        "returnOnEquity": rng.normal(0.15, 0.08), "profitMargins": rng.normal(0.1, 0.06),
        "operatingMargins": rng.normal(0.16, 0.07), "revenueGrowth": rng.normal(0.1, 0.12),
        "earningsGrowth": rng.normal(0.1, 0.2), "trailingPE": rng.uniform(8, 80),
        "priceToBook": rng.uniform(1, 12), "freeCashflow": rng.normal(2e9, 3e9), "marketCap": 1e11,
        "heldPercentInsiders": rng.uniform(0.1, 0.75), "heldPercentInstitutions": rng.uniform(0.05, 0.5),
        "debtToEquity": rng.gamma(1.5, 45), "currentRatio": rng.uniform(0.6, 2.8),
        "currentPrice": 1000, "targetMeanPrice": 1000 * rng.normal(1.08, 0.12),
        "numberOfAnalystOpinions": int(rng.integers(0, 35)), "recommendationMean": rng.uniform(1.5, 3.8),
    }
    tone = rng.normal(0, 1)
    pick = lambda pool, k: [pool[i].format(c=company) for i in rng.integers(0, len(pool), k)]  # noqa: E731
    news = pick(_DEMO_POS, int(max(0, 4 + 3 * tone))) + pick(_DEMO_NEG, int(max(0, 4 - 3 * tone)))
    if rng.random() < 0.08:
        news += pick(_DEMO_FLAG, 1)
    forums = pick(_DEMO_POS, int(rng.integers(0, 5))) + pick(_DEMO_NEG, int(rng.integers(0, 4)))
    out = {
        "fundamentals": score_fundamentals(info),
        "debt": score_debt(info, float(rng.uniform(0.8, 25)), sector),
        "analysts": score_analysts(info),
        "delivery": score_delivery(float(rng.uniform(20, 75)), 45.0),
        "filings": score_filings(pick(_DEMO_POS + _DEMO_NEG, int(rng.integers(0, 5)))),
        "news": score_news(news),
        "forums": score_forums(forums),
    }
    for r in out.values():
        r.details["Data"] = "DEMO (made-up)"
    return out
