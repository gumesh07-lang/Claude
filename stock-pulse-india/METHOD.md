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

A gradient-boosted tree model learns from about 3 years of history which combinations came before rises. It is **tested on the most recent year, which it never saw**, with a gap so no answer leaks in. Its probabilities are then calibrated so that "60%" has historically meant about 60%. See the *Backtest* screen.

### Step 2: research on the shortlist

The top stocks by model probability, plus the hottest few, get deeper research:

| Source | What it looks at |
|---|---|
| Company figures | Return on equity, margins, free cash flow, revenue and earnings growth, P/E, promoter and institutional holding |
| Debt & equity | Debt-to-equity, interest coverage, current ratio (skipped for banks and lenders) |
| Analyst targets | Mean price target against today's price, buy/sell consensus, number of analysts |
| NSE delivery % | Share of traded shares actually taken into demat (real buying, not intraday trading) |
| Company filings | NSE corporate announcements in the last 30 days (orders, buybacks, results…) |
| News | Google News India headlines from the last 7 days |
| Forums | Posts in r/IndianStockMarket, r/IndiaInvestments, r/DalalStreetTalks, r/StockMarketIndia from the last 7 days |

Each source gives a score from −1 (bearish) to +1 (bullish) and a confidence (how much data it had).

### Step 3: combining the evidence

Starting from the model's probability, each source nudges it up or down:

`log-odds(final) = log-odds(model) + Σ weight × score × confidence × 0.4 − penalty × warning signs`

**Warning signs** (fraud, investigations, pledged shares, high debt, weak interest coverage, auditor exits, defaults, short-seller reports) each pull the probability down.

Stocks are **ranked** by how far they beat the average, plus a bonus for each of the 8 sources that agrees (is bullish), minus warning signs.

### Honest limits

- Only the price & volume model is tested against history. The research weights are judgment; adjust them in the sidebar.
- Free data has gaps. Yahoo's figures for Indian companies can be out of date; NSE and Reddit may block frequent requests (the source then shows "no data" and simply doesn't count).
- Headline sentiment uses word lists, not a full language model, so sarcasm and nuance are missed.
- Past patterns don't guarantee future returns. **This is a research aid, not investment advice.**
