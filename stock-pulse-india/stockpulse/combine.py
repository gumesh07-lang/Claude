"""Combine the price/volume probability with the research sources.

Works in log-odds, the natural scale for adding evidence:

    logit(p_final) = logit(p_technical)
                     + sum over sources:  weight * score * confidence * NUDGE
                     - RED_FLAG_PENALTY * number_of_red_flags

With the default weight of 1, a source that is fully bullish and fully confident
moves a 50% stock to about 54%: deliberately modest, because on real data the
price model's own edge is only a few percentage points and these sources are
not tested against history. The weights are adjustable in the sidebar: only
the technical model is tested against history, so these nudges are judgment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .research import SOURCES, SourceResult

NUDGE = 0.15
RED_FLAG_PENALTY = 0.35
AGREE_THRESHOLD = 0.15  # a source "agrees" (bullish) above this score

# Company figures and debt are 0 by default: tested on 2019-2026 (check_fundamentals.py),
# their nudges made the picks worse at 20, 60 and 120 days. They're still shown,
# as the separate "Business quality" score, and their warning signs still count.
DEFAULT_WEIGHTS = {
    "fundamentals": 0.0, "debt": 0.0, "analysts": 0.8, "delivery": 0.6,
    "filings": 0.6, "news": 0.8, "forums": 0.4,
}
QUALITY_SOURCES = ("fundamentals", "debt")


def quality_score(research: dict[str, SourceResult]) -> float:
    """Business quality, 0-100, from company figures and debt. Information for
    long-term holders; it doesn't move the probability."""
    vals = [research[s].score for s in QUALITY_SOURCES
            if s in research and research[s].confidence > 0]
    return float(50 * (np.mean(vals) + 1)) if vals else float("nan")


def logit(p: float) -> float:
    p = float(np.clip(p, 1e-4, 1 - 1e-4))
    return float(np.log(p / (1 - p)))


def sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def technical_vote(p_tech: float, base_rate: float, spread: float = 0.05) -> float:
    """The model probability as a -1..1 score: how many 'spreads' (standard
    deviations of today's probabilities) above the average stock, halved."""
    return float(np.clip((p_tech - base_rate) / (2 * spread), -1, 1))


def combine_one(p_tech: float, base_rate: float, research: dict[str, SourceResult],
                weights: dict[str, float] | None = None,
                red_flag_penalty: float = RED_FLAG_PENALTY, spread: float = 0.05,
                cautions: list[str] | None = None) -> dict:
    """cautions: notes about the price itself (extreme situations); shown, never penalised."""
    weights = weights or DEFAULT_WEIGHTS
    notes = list(cautions or [])
    x = logit(p_tech)
    votes = {"technical": technical_vote(p_tech, base_rate, spread)}
    flags: list[str] = []
    contributions = {}
    for src, r in research.items():
        w = weights.get(src, 0.0)
        c = w * r.score * r.confidence * NUDGE
        contributions[src] = c
        x += c
        if r.confidence > 0:
            votes[src] = r.score
        flags.extend(r.red_flags)
        notes.extend(getattr(r, "cautions", []) or [])   # older snapshots lack the field
    flags = sorted(set(flags))
    x -= red_flag_penalty * len(flags)
    p_final = sigmoid(x)
    # Only sources that count (weight above 0) can agree; the rest are shown, not counted.
    available = [s for s in SOURCES if s in votes and (s == "technical" or weights.get(s, 0.0) > 0)]
    agree = [s for s in available if votes[s] > AGREE_THRESHOLD]
    edge = p_final - base_rate
    return {
        "p_final": p_final,
        "edge": edge,
        "agree_count": len(agree),
        "sources_available": len(available),
        "agreeing": agree,
        "votes": votes,
        "contributions": contributions,
        "red_flags": flags,
        "cautions": list(dict.fromkeys(notes)),
        "quality": quality_score(research),
        # Ranking: beat the average by a lot, with many independent sources agreeing.
        "conviction": 100 * edge + 1.5 * len(agree) - 3 * len(flags),
    }


def combine_all(scores: pd.DataFrame, base_rate: float | None,
                research_by_symbol: dict[str, dict[str, SourceResult]],
                weights: dict[str, float] | None = None,
                red_flag_penalty: float = RED_FLAG_PENALTY) -> pd.DataFrame:
    """scores: one row per symbol with at least p_technical. Returns it enriched and ranked.

    base_rate None = today's average model probability (the 'average stock')."""
    if base_rate is None:
        base_rate = float(scores["p_technical"].mean())
    spread = max(float(scores["p_technical"].std()), 0.005) if len(scores) > 1 else 0.05
    rows = []
    for _, r in scores.iterrows():
        res = research_by_symbol.get(r["symbol"], {})
        tech = r.get("cautions")
        c = combine_one(r["p_technical"], base_rate, res, weights, red_flag_penalty, spread,
                        tech if isinstance(tech, list) else None)
        row = r.to_dict() | {k: v for k, v in c.items() if k not in ("votes", "contributions")}
        row["researched"] = bool(res)
        for s in SOURCES:
            row[f"vote_{s}"] = c["votes"].get(s, np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["researched", "conviction"], ascending=[False, False]).reset_index(drop=True)
