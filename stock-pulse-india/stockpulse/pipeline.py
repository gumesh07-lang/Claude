"""End-to-end scan: prices -> features -> model -> research on the shortlist."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from . import data, extremes, forecast, research
from .features import build_panel, heat_score
from .model import ModelReport, train_and_test
from .universe import NAMES, SECTORS, UNIVERSE

log = logging.getLogger(__name__)


@dataclass
class ScanResult:
    mode: str
    exchange: str
    as_of: pd.Timestamp
    scores: pd.DataFrame                      # one row per stock, today's features + p_technical
    report: ModelReport
    research: dict[str, dict[str, research.SourceResult]]
    prices: dict[str, pd.DataFrame]
    index_close: pd.Series
    skipped: list[str] = field(default_factory=list)
    forecast: "forecast.ForecastReport | None" = None   # accuracy of the multi-period forecasts

    @property
    def avg_prob(self) -> float:
        """Today's average model probability across all stocks: the 'average stock'."""
        return float(self.scores["p_technical"].mean())

    @property
    def prob_spread(self) -> float:
        """How spread out today's model probabilities are (std, with a floor)."""
        return max(float(self.scores["p_technical"].std()), 0.005)


def run_scan(mode: str = "demo", exchange: str = "NSE", top_k: int = 30, horizon: int = 20,
             symbols: list[str] | None = None, progress=None) -> ScanResult:
    """mode: 'demo' (made-up data, works offline) or 'live' (Yahoo, NSE, Google News, Reddit)."""
    symbols = symbols or [s for s, _, _ in UNIVERSE]
    say = progress or (lambda frac, msg: log.info(msg))

    say(0.05, "Downloading price history…")
    if mode == "live":
        prices, index_close, skipped = data.fetch_prices(symbols, exchange)
    else:
        prices, index_close, skipped = data.demo_prices(symbols)
    if len(prices) < 10:
        raise RuntimeError(f"Only {len(prices)} stocks had usable price data. "
                           "Check your internet connection, or try Demo mode.")

    say(0.25, "Training and testing the price & volume model…")
    panel = build_panel(prices, index_close, horizon)
    _, report, today = train_and_test(panel, horizon)

    say(0.35, "Forecasting returns over 5, 20, 30 and 60 days…")
    known = {horizon: today.set_index("symbol")["p_technical"]}
    fc, fc_report = forecast.run(panel, known_prob=known)
    today = today.merge(fc, on="symbol", how="left")
    # Cautions for stocks far outside their usual range (shown, not penalised).
    ext = extremes.cautions(panel, today["date"].max())
    today = today.merge(ext, on="symbol", how="left")
    today["cautions"] = today["cautions"].map(lambda c: c if isinstance(c, list) else [])
    today["n_extreme"] = today["n_extreme"].fillna(0).astype(int)
    today["heat"] = today.apply(heat_score, axis=1)
    today["company"] = today["symbol"].map(NAMES)
    today["sector"] = today["symbol"].map(SECTORS)
    today = today.sort_values("p_technical", ascending=False).reset_index(drop=True)

    # Shortlist: best model probability, with a few of the hottest stocks added too.
    shortlist = list(today.head(top_k)["symbol"])
    for s in today.nlargest(max(3, top_k // 5), "heat")["symbol"]:
        if s not in shortlist:
            shortlist.append(s)

    say(0.45, f"Researching {len(shortlist)} shortlisted stocks…")
    fn = research.research_live if mode == "live" else research.research_demo
    nse = research.NSESession() if mode == "live" else None
    delivery = research.fetch_delivery_table() if mode == "live" else None
    deals = research.fetch_deals_table(nse) if mode == "live" else None
    if mode == "live":
        log.info("Bulk/block deals: %s", "unavailable" if deals is None else f"{len(deals)} in the last week")
    results: dict[str, dict] = {}

    def one(sym):
        kw = {"exchange": exchange, "nse": nse}
        if mode == "live":
            kw["delivery_table"] = delivery
            kw["deals"] = deals
            close = prices[sym]["Close"].dropna()
            kw["month_ago"] = float(close.iloc[-21]) if len(close) > 21 else None
        return sym, fn(sym, NAMES.get(sym, sym), SECTORS.get(sym, ""), **kw)

    # Few workers: NSE and Reddit rate-limit aggressive clients.
    with ThreadPoolExecutor(max_workers=4 if mode == "live" else 8) as ex:
        for i, (sym, res) in enumerate(ex.map(one, shortlist)):
            results[sym] = res
            say(0.45 + 0.5 * (i + 1) / len(shortlist), f"Researched {sym}")

    say(1.0, "Done")
    return ScanResult(mode, exchange, pd.Timestamp(today["date"].max()), today, report,
                      results, prices, index_close, skipped, fc_report)
