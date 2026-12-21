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
| Analyst targets | Mean price target, buy/sell consensus, number of analysts. Targets are revised slowly, so after a fall the upside is measured from the higher of today's price and the price a month ago, and confidence is halved when the price moved over 10% in a month |
| NSE delivery % | Share of traded shares actually taken into demat (real buying, not intraday trading), latest day against its 2-week average, from NSE's daily file. Not counted on a day with a bulk or block deal, which is delivered in full and says nothing about broad buying |
| Company filings | NSE corporate announcements in the last 30 days. Orders, buybacks, results and similar events count; housekeeping (new subsidiaries, director changes, debentures, trading window, newspaper notices, analyst meets) is neutral; the exchange asking the company for a clarification pulls the score down |
| News | Google News India headlines from the last 7 days |
| Forums | The last 7 days of posts on the stock's Moneycontrol message board (tip-group ads filtered out), plus four Indian subreddits when Reddit keys are set. Moneycontrol's buy/sell/hold vote, technical rating and AI summary of the discussion are shown on the Deep dive screen but not scored. Claims made in anonymous posts never count as warning signs. |

Each source gives a score from −1 (bearish) to +1 (bullish) and a confidence (how much data it had).

### Step 3: combining the evidence

Starting from the model's probability, each source nudges it up or down:

`log-odds(final) = log-odds(model) + Σ weight × score × confidence × 0.15 − penalty × warning signs`

The nudges are kept small on purpose: together they can move a probability by a few points, not turn an average stock into a sure thing. Fundamentals, debt and delivery have now been tested against history (below); news, forums, filings and analysts can't be, because there's no free archive of what they said in past years.

**Warning signs** (fraud, investigations, pledged shares, promoters selling 3+ points of their stake in a year, two loss-making quarters, high debt, weak interest coverage, auditor exits, defaults, short-seller reports) each pull the probability down.

**Cautions** are shown next to a stock but don't change its probability:

- *Bulk or block deal* in the last week (NSE's deal lists): a big holder bought or sold in one go, so a volume spike may be one trade rather than broad interest.
- *Extreme situation*: 5 or more price/volume signals beyond their usual 1%–99% range. Tested on 2019–2026 (205,052 stock-days, `check_extremes.py`): the model was not over-confident there (those stocks rose more often than it predicted, 61% vs 58%), but they fell hard more often. Among the model's top-10 picks, 16.5% of the extreme ones fell over 10% within 20 days, against 5.4% of the others. Lowering their probability would have cost return, so they are flagged instead.
- *Heavy-volume sell-off* in the last 5 days (5x normal volume, 3%+ fall): the model saw only 302 such days in eight years and was slightly over-confident after them.
- *Stale analyst targets* and *exchange clarifications* (see the table above).

Stocks are **ranked** by how far they beat the average, plus a bonus for each counted source that agrees (is bullish), minus warning signs. A source with weight 0 is shown but not counted.

**Company figures and debt are set to 0 by default.** Tested on 2019–2026 (below), their nudges made the picks worse at 20, 60 and 120 days. They're shown instead as a separate **Business quality** score (0–100), as information for long-term holders. Their warning signs, such as two loss-making quarters, still count.

### Expected return over 5, 20, 30 and 60 days

For each period (in trading days) two more models learn from the same price and volume signals:

- **Chance up:** a calibrated classifier for the chance the price is higher at the end of the period. For 20 days it is the main model's figure.
- **Expected return:** a regressor for the average return over the period. The model can't time the whole market, so every forecast starts from the long-run average return for the period. Each stock's difference from the day's average is then shrunk to what really happened on held-back recent data. The shrink factor is kept between 0.1 and 1.

The table shows them as **+2.1% (58%)**: about +2.1% expected on average, with a 58% chance of being higher.

**How accurate (NSE, 2019–2026, each year's models trained only on earlier years):**

| Period | Rank correlation of forecast with actual | Top 10 by forecast | All stocks | Chance up shown (top 10) | Actually rose (top 10) |
|---|---|---|---|---|---|
| 5 days | 0.023 | +0.36% | +0.16% | 54% | 51% |
| 20 days | 0.035 | +3.10% | +2.00% | 58% | 58% |
| 30 days | 0.024 | +3.33% | +2.63% | 60% | 54% |
| 60 days | 0.020 | +8.95% | +6.28% | 62% | 62% |

What this means:
- The forecasts rank stocks slightly better than chance. Picking the 10 highest forecasts beat the average stock at every period.
- The edge is small and uneven. Outside the very top picks, a higher forecast didn't reliably mean a higher return.
- The chance-up figures are mostly the market's normal rate of rising for that period: about 53% over 5 days and about 60% over 60 days. They barely separate one stock from another.
- For a single stock, the actual return will often be far from the forecast. Use the forecasts to compare stocks, not to predict one stock's price.

### Do fundamentals help? (tested December 2026)

`check_fundamentals.py` replays 2019–2026 on the NSE list (108 stocks), using Screener.in's history: weekly P/E, price-to-book, EV/EBITDA and delivery %, trailing-12-month EPS, sales and EBITDA, quarterly margins, and annual debt, interest and ROCE. Each figure is used only from the date it was public (quarterly results 45–60 days after the quarter, annual figures 75 days after the year end). Each year's model is trained only on earlier years. Picks: top 10 every 20 trading days, held 20 days.

| Method | Top 10, avg per 20 days | All stocks | Edge | Years beating all |
|---|---|---|---|---|
| A. Price/volume model alone | 2.29% | 1.94% | +0.35% | 4 of 8 |
| B. A + the dashboard's fundamentals, debt and delivery nudges | 1.93% | 1.94% | −0.01% | 2 of 8 |
| B2. B, ranked by conviction as the dashboard does | 1.91% | 1.94% | −0.03% | 4 of 8 |
| C. Model retrained with the Screener figures as inputs | 1.82% | 1.94% | −0.13% | 3 of 8 |
| D. Fundamentals, debt and delivery alone | 1.58% | 1.94% | −0.36% | 3 of 8 |

**Verdict:** for 20-day moves, none of the Screener figures predicted returns reliably. Every figure's average rank correlation with the next 20 days' return was between −0.03 and +0.02, and none was statistically significant. Adding them didn't improve the picks and probably diluted the price model's small edge. The best hints were rising delivery %, improving operating margins and EPS growth (slightly positive). Low debt and high interest coverage were slightly *negative*: leveraged companies did better in this period. Fundamentals usually matter over longer holding periods than 20 days, and this test doesn't cover that. Promoter and institutional holdings are left out because Screener only has three years of them. Screener's history includes later restatements, and the list is today's large companies, so all methods are flattered a little.

**Warning signs as a filter (tested December 2026).** Stocks with two loss-making quarters, high debt or weak interest cover rose *more* on average in 2019–2026: +3.3% against +1.8% over 20 days, and +10.8% against +5.5% over 60 days. They also crashed far more often: 13% fell more than 10% in 20 days, against 7% of other stocks, and 19% for loss-makers. Their warnings mark higher risk, not lower returns. Keeping them out of the price model's top 10 had this effect:

| Holding | Top 10 return, keeping them | Top 10 return, skipping them | Top 10 that fell >10%, keeping | Top 10 that fell >10%, skipping |
|---|---|---|---|---|
| 20 days | 2.18% | 2.02% | 8.6% | 7.3% |
| 60 days | 5.67% | 4.96% | 16.2% | 14.7% |

The dashboard's warning penalty removes them from the top picks in almost exactly the same way. It is kept as a safety choice: it gives up a little return for fewer big falls. To favour return instead, set "Penalty per warning sign" to 0 in the sidebar.

### Honest limits

- The price & volume model and the fundamentals, debt and delivery nudges are tested against history (above); the other research weights are judgment. Adjust any of them in the sidebar.
- Free data has gaps. Yahoo's figures for Indian companies can be out of date; NSE and Reddit may block frequent requests (the source then shows "no data" and simply doesn't count).
- Headline and post sentiment uses English word lists, not a full language model, so sarcasm, nuance and Hindi or Hinglish posts are missed.
- Past patterns don't guarantee future returns. **This is a research aid, not investment advice.**
