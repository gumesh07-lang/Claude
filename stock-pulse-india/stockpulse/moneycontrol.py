"""Moneycontrol message boards (MMB): recent posts, buy/sell/hold votes and an AI summary.

Uses the same public endpoints the forum website calls; no login needed. Many
posts are ads for paid tip groups, so those are filtered out before scoring.
"""
from __future__ import annotations

import html as htmllib
import re
from datetime import datetime, timedelta

from .research import UA

SUGGEST = "https://www.moneycontrol.com/mccode/common/autosuggestion_solr.php"
API = "https://api.moneycontrol.com/mcapi/v2/mmb"
HEADERS = UA | {"Referer": "https://mmb.moneycontrol.com/", "Origin": "https://mmb.moneycontrol.com"}

SPAM = re.compile(
    r"telegram|whats\s*app|whtsapp|whtszap|wh?ats?app|wtsapp|\bjoin\b|\bping+\b|channel|chnnel|subscribe|"
    r"contact|call\s*me|dm\s*me|inbox|\b\d{5,}\b|free\s*(?:tips|calls)|accuracy|premium|paid\s*(?:calls|group)|"
    r"jackpot|sure\s*shot|link\s*in\s*bio|https?://|www\.|trading updates|entry and exit|serious trade|"
    r"clear (?:entry|levels)|intraday calls|f&o calls|stock futures and options",
    re.I)

_topics: dict[str, tuple[str, str] | None] = {}


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", htmllib.unescape(str(text or "")))).strip()


def is_spam(text: str) -> bool:
    return bool(SPAM.search(text))


def pick_topic(symbol: str, hits: list[dict]) -> tuple[str, str] | None:
    """(sc_id, topic_id) of the hit whose listed codes include this NSE symbol exactly."""
    for h in hits:
        codes = [c.strip().upper() for c in plain(h.get("pdt_dis_nm", "")).split(",")]
        codes = [c.split()[-1] if c else c for c in codes]  # first item is "Name ISIN"
        m = re.search(r"-(\d+)\.html", h.get("forum_topics_url") or "")
        if symbol.upper() in codes and m and h.get("sc_id"):
            return h["sc_id"], m.group(1)
    return None


def lookup(symbol: str, session) -> tuple[str, str] | None:
    if symbol not in _topics:
        r = session.get(SUGGEST, params={"classic": "true", "query": symbol, "type": "1", "format": "json"},
                        headers=UA, timeout=15)
        r.raise_for_status()
        _topics[symbol] = pick_topic(symbol, r.json() or [])
    return _topics[symbol]


def fetch_posts(topic_id: str, session, days: int = 7, page_size: int = 30, max_pages: int = 4
                ) -> tuple[list[str], int, dict]:
    """Posts from the last `days` days: (non-spam texts, spam count, topic details)."""
    cutoff = datetime.now() - timedelta(days=days)
    texts, spam, details = [], 0, {}
    for page in range(max_pages):
        r = session.get(f"{API}/get-messages/", headers=HEADERS, timeout=15,
                        params={"section": "topic", "sectionId": topic_id, "limitStart": page * page_size,
                                "limitCount": page_size, "msgIdReference": ""})
        r.raise_for_status()
        data = r.json().get("data")
        if not isinstance(data, dict):
            break
        details = details or data.get("topicDetails") or {}
        msgs = data.get("list") or []
        older = False
        for m in msgs:
            try:
                when = datetime.strptime(m.get("ent_date", ""), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if when < cutoff:
                older = True
                continue
            text = plain(m.get("message", ""))
            if not text:
                continue
            if is_spam(text):
                spam += 1
            else:
                texts.append(text)
        if older or len(msgs) < page_size:
            break
    return texts, spam, details


def fetch_sentimeter(sc_id: str, session) -> dict | None:
    r = session.get(f"{API}/get-market-sentiments", params={"scId": sc_id}, headers=HEADERS, timeout=15)
    d = (r.json().get("data") or {}) if r.ok else {}
    s = d.get("sentimeter") if isinstance(d, dict) else None
    return s or None


def fetch_summary(topic_id: str, sc_id: str, session) -> str | None:
    r = session.get(f"{API}/get-ai-summary", params={"topicId": topic_id, "scId": sc_id},
                    headers=HEADERS, timeout=20)
    d = (r.json().get("data") or {}) if r.ok else {}
    if isinstance(d, dict) and d.get("status") == "success" and d.get("result"):
        return plain(d["result"])
    return None


def fetch(symbol: str, session=None) -> dict | None:
    """Everything Moneycontrol's forum has on a stock, or None if it can't be found."""
    import requests
    s = session or requests.Session()
    found = lookup(symbol, s)
    if not found:
        return None
    sc_id, topic_id = found
    posts, spam, topic = fetch_posts(topic_id, s)
    out = {"posts": posts, "spam": spam, "topic": topic, "sc_id": sc_id, "topic_id": topic_id}
    try:
        out["sentimeter"] = fetch_sentimeter(sc_id, s)
    except Exception:  # noqa: BLE001
        out["sentimeter"] = None
    try:
        out["summary"] = fetch_summary(topic_id, sc_id, s)
    except Exception:  # noqa: BLE001
        out["summary"] = None
    return out
