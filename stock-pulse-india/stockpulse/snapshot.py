"""Saved scans, so the dashboard can open instantly instead of re-running the scan.

A scheduled GitHub Actions job runs the full scan each weekday and publishes it
to the repository's `scan-data` branch. The dashboard (on Streamlit Cloud or a
computer) downloads that file when its settings match, and only runs a scan
itself when they don't or the user asks for a fresh one.

Files are only ever read from this repository's own branch, written by its own
workflow.
"""
from __future__ import annotations

import gzip
import io
import pickle
from datetime import datetime, timezone
from pathlib import Path

REPO = "gumesh07-lang/Claude"
BRANCH = "scan-data"
DEFAULT_TOP_K = 30
DEFAULT_HORIZON = 20
KEEP_PRICE_DAYS = 300  # enough for the Deep dive chart and its 200-day average


def filename(exchange: str, horizon: int = DEFAULT_HORIZON, top_k: int = DEFAULT_TOP_K) -> str:
    return f"scan-{exchange}-h{horizon}-k{top_k}.pkl.gz"


def url(exchange: str, horizon: int = DEFAULT_HORIZON, top_k: int = DEFAULT_TOP_K) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{filename(exchange, horizon, top_k)}"


def slim(scan):
    """Drop what the dashboard doesn't need (old price history) to keep the file small."""
    scan.prices = {s: df.tail(KEEP_PRICE_DAYS) for s, df in scan.prices.items()}
    scan.index_close = scan.index_close.tail(KEEP_PRICE_DAYS)
    return scan


def dumps(scan) -> bytes:
    payload = {"saved_at": datetime.now(timezone.utc), "scan": slim(scan)}
    return gzip.compress(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def loads(blob: bytes) -> tuple[datetime, object]:
    payload = pickle.load(io.BytesIO(gzip.decompress(blob)))
    return payload["saved_at"], payload["scan"]


def save(scan, folder: Path, exchange: str, horizon: int = DEFAULT_HORIZON,
         top_k: int = DEFAULT_TOP_K) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename(exchange, horizon, top_k)
    path.write_bytes(dumps(scan))
    return path


def fetch(exchange: str, horizon: int = DEFAULT_HORIZON, top_k: int = DEFAULT_TOP_K,
          max_age_hours: float = 96) -> tuple[datetime, object] | None:
    """The published scan if it exists and is recent enough (4 days covers weekends)."""
    import requests
    try:
        r = requests.get(url(exchange, horizon, top_k), timeout=30)
        if r.status_code != 200:
            return None
        saved_at, scan = loads(r.content)
    except Exception:  # noqa: BLE001 - any problem means: run the scan instead
        return None
    age = (datetime.now(timezone.utc) - saved_at).total_seconds() / 3600
    return (saved_at, scan) if age <= max_age_hours else None
