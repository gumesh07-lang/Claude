# Stock Pulse India

A dashboard that finds **BSE and NSE stocks that are hot right now and likely to rise**, and shows how sure it is and why.

It estimates, for each of about 110 liquid Indian stocks, the probability that the price is higher in about a month. It combines:

- **Price & volume** (all stocks): momentum, moving averages, RSI, MACD, 52-week highs, volume spikes, buying versus selling volume, strength against the Nifty or Sensex. A machine-learning model learns from about 3 years of history and is tested on a later period it never saw.
- **Company figures:** return on equity, margins, cash flow, growth, valuation, promoter and institutional holding
- **Debt & equity:** debt-to-equity, interest coverage, current ratio
- **Analyst price targets**
- **NSE delivery %** and **company filings**
- **News** (Google News India) and **forums** (four Indian stock-market subreddits)

Warning signs (fraud, investigations, pledged shares, high debt) pull the probability down. Stocks are ranked by how far they beat the average and how many of the 8 sources agree.

## Screens

| Screen | What it shows |
|---|---|
| **Top picks** | Heat against probability chart, a grid of which sources agree, a ranking table you can download as CSV |
| **Deep dive** | Price chart, how each source moved the probability, every signal and headline for one stock |
| **Backtest** | The model's accuracy on the unseen test period, a top-10 strategy against all stocks, a calibration check |
| **Method** | How it all works, and its limits |

## Run it on your computer

You need [Python 3.10 or newer](https://www.python.org/downloads/).

```bash
git clone https://github.com/gumesh07-lang/Claude.git
cd Claude/stock-pulse-india
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens the dashboard. It starts in **Demo** mode (made-up data, works offline). Choose **Live** in the sidebar for real data. The first live scan takes a few minutes, mostly for the research step, and the result is then cached for 6 hours. Use **Re-run scan** to refresh.

Run the tests with `python -m pytest`.

## Project layout

```
app.py                  the Streamlit dashboard
stockpulse/universe.py  the stock list (edit to add or remove stocks)
stockpulse/data.py      price download (Yahoo Finance) and demo data
stockpulse/features.py  price & volume signals
stockpulse/model.py     the model, the time-split test and calibration
stockpulse/research.py  company figures, debt, analysts, NSE, news, Reddit
stockpulse/combine.py   combining the evidence into one probability
stockpulse/pipeline.py  runs the whole scan
METHOD.md               the explanation shown on the Method screen
```

## Limits

- Only the price & volume model is tested against history. How much the other sources move the probability is judgment; you can change the weights in the sidebar.
- Free data has gaps. Yahoo's figures for Indian stocks can be out of date, and NSE and Reddit may block frequent requests. A source that fails shows "no data" and doesn't count.
- Stock codes change after renames. Codes Yahoo doesn't recognise are skipped, so edit `stockpulse/universe.py` if a stock is missing.
- **Not investment advice.** Probabilities are estimates and can be wrong.

## Ideas for later

NSE bulk and block deals, pledged-share data, an AI read of filings and earnings calls, email or Telegram alerts, a scheduled daily scan.
