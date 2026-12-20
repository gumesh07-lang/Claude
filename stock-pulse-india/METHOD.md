### What the probability means

For each stock: **the chance its price is higher after the look-ahead period** (20 trading days by default, about one month). The average stock's chance is shown alongside, because in a rising market most stocks go up; what matters is how far a stock beats that average.

### Step 1: price & volume model (every stock)

23 signals computed from daily prices and volumes, each also ranked against all other stocks on the same day:

- **Momentum:** 1-week, 1-month, 3-month and 6-month returns
- **Trend:** price against its 20-, 50- and 200-day averages; 50-day against 200-day
- **Oscillators:** RSI (14), MACD histogram and its change
- **Breakouts:** distance from the 52-week high and low, new 20-day highs
- **Volume:** volume spikes, buying versus selling volume, on-balance volume
- **Risk:** volatility and average true range
- **Relative strength:** return against the Nifty 50 (NSE) or Sensex (BSE)

A gradient-boosted tree model learns from up to 10 years of history which combinations came before rises. It is **tested year by year**: for each recent year it is trained only on earlier data, with a gap so no answer leaks in. On real NSE data from 2019 to 2026 its top 10 picks beat the average stock in 5 of 8 years, by about 0.4 percentage points a month on average. That is a small edge, and some years lose. Its probabilities are then calibrated so that "60%" has historically meant about 60%. See the *Backtest* screen.

### Step 2: research on the shortlist

The top stocks by model probability, plus the hottest few, get deeper research:

| Source | What it looks at |
|---|---|
| Company figures | From Screener.in (Yahoo as a fallback): return on equity and on capital, latest quarter's sales and profit against a year earlier, margins, free cash flow, P/E, promoter holding and its 1-year change, foreign and domestic institutions buying or selling |
| Debt & equity | Debt-to-equity and interest coverage from Screener.in's balance sheet and P&L (skipped for banks and lenders) |
| Analyst targets | Mean price target against today's price, buy/sell consensus, number of analysts |
| NSE delivery % | Share of traded shares actually taken into demat (real buying, not intraday trading), latest day against its 2-week average, from NSE's daily file |
| Company filings | NSE corporate announcements in the last 30 days (orders, buybacks, results…) |
| News | Google News India headlines from the last 7 days |
| Forums | The last 7 days of posts on the stock's Moneycontrol message board (tip-group ads filtered out), plus four Indian subreddits when Reddit keys are set. Moneycontrol's buy/sell/hold vote, technical rating and AI summary of the discussion are shown on the Deep dive screen but not scored. Claims made in anonymous posts never count as warning signs. |

Each source gives a score from −1 (bearish) to +1 (bullish) and a confidence (how much data it had).

### Step 3: combining the evidence

Starting from the model's probability, each source nudges it up or down:

`log-odds(final) = log-odds(model) + Σ weight × score × confidence × 0.15 − penalty × warning signs`

The nudges are kept small on purpose: these sources are not tested against history, so together they can move a probability by a few points, not turn an average stock into a sure thing.

**Warning signs** (fraud, investigations, pledged shares, promoters selling 3+ points of their stake in a year, two loss-making quarters, high debt, weak interest coverage, auditor exits, defaults, short-seller reports) each pull the probability down.

Stocks are **ranked** by how far they beat the average, plus a bonus for each of the 8 sources that agrees (is bullish), minus warning signs.

### Honest limits

- Only the price & volume model is tested against history. The research weights are judgment; adjust them in the sidebar.
- Free data has gaps. Yahoo's figures for Indian companies can be out of date; NSE and Reddit may block frequent requests (the source then shows "no data" and simply doesn't count).
- Headline and post sentiment uses English word lists, not a full language model, so sarcasm, nuance and Hindi or Hinglish posts are missed.
- Past patterns don't guarantee future returns. **This is a research aid, not investment advice.**
