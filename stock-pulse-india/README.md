# Stock Pulse India

A dashboard that finds **BSE and NSE stocks that are hot right now and likely to rise**, and shows how sure it is and why.

It estimates, for each of about 110 liquid Indian stocks, the probability that the price is higher in about a month. It combines:

- **Price & volume** (all stocks): momentum, moving averages, RSI, MACD, 52-week highs, volume spikes, buying versus selling volume, strength against the Nifty or Sensex. A machine-learning model learns from up to 10 years of history and is tested year by year on periods it never saw.
- **Company figures** (from Screener.in, with Yahoo as a fallback): returns on equity and capital, quarterly sales and profit growth, margins, cash flow, valuation, and promoter and institutional holding trends
- **Debt & equity:** debt-to-equity and interest coverage
- **Analyst price targets**
- **NSE delivery %** and **company filings**
- **News** (Google News India) and **forums** (Moneycontrol message boards, plus four Indian stock-market subreddits)

Warning signs (fraud, investigations, pledged shares, high debt) pull the probability down. Cautions (a bulk or block deal, an extreme price/volume situation, stale analyst targets, an exchange clarification request) are shown next to the stock without changing its probability. Stocks are ranked by how far they beat the average and how many of the 8 sources agree.

## Screens

| Screen | What it shows |
|---|---|
| **Top picks** | Heat against probability chart, a grid of which sources agree, a ranking table you can download as CSV |
| **Deep dive** | Price chart, how each source moved the probability, every signal and headline for one stock |
| **Email alerts** | Choose criteria, preview the email, send it now |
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

Your browser opens the dashboard. It starts with **Live** data. Choose **Demo** in the sidebar for made-up data that works offline. The first live scan takes a few minutes, mostly for the research step, and the result is then cached for 6 hours. Use **Re-run scan** to refresh.

**On Windows** you can instead double-click `Start Stock Pulse.bat` in the `stock-pulse-india` folder. The first time, it sets everything up.

Run the tests with `python -m pytest`.

## Reddit (optional, free)

The forums source always reads Moneycontrol's message boards, and adds four Indian stock-market subreddits if you set up Reddit. Reddit only answers programs that log in with an API key:

1. Signed in to Reddit, open https://www.reddit.com/prefs/apps and click **create another app**.
2. Choose **script**, give it any name (for example *stock-pulse*), and put `http://localhost:8080` as the redirect URL. Click **create app**.
3. The client ID is the short code under the app's name; the secret is labelled **secret**. Add both to `.streamlit/secrets.toml`:
   ```toml
   REDDIT_CLIENT_ID = "the short code"
   REDDIT_CLIENT_SECRET = "the secret"
   ```

Without keys, the forums source uses Moneycontrol alone.

## Daily scan (for a fast dashboard)

A full live scan is heavy: about 10 years of prices, a dozen model fits and research on 30+ stocks. The free Streamlit Cloud servers slow an app down when it does that, so GitHub does it instead. The workflow `.github/workflows/stock-pulse-scan.yml` runs both NSE and BSE at 18:13 IST every weekday and saves the results to the `scan-data` branch. The dashboard loads that saved scan in seconds when its settings match the defaults: a 20-day look-ahead and 30 stocks researched. With any other settings, or when you press **Re-run scan**, it runs a full scan itself. To refresh by hand, open *Actions → Stock Pulse daily scan → Run workflow*. If you set up Reddit, add the same two keys as repository secrets (`REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`) so the daily scan uses them too.

## Track record (real results)

Each daily scan also saves its picks and forecasts for every stock to `picks.csv` on the `pick-log` branch. Later scans grade them against real prices: bought at the next morning's open, sold at the close 5, 20, 30 and 60 trading days later. The branch only ever gets new commits, so its history shows each pick was recorded before its result. The **Track record** screen shows the results. Give it a few months before drawing conclusions.

## Email alerts

An alert lists the researched stocks that pass your criteria. By default those are:
- a final probability of at least 60%
- at least 5 of the 8 sources agreeing
- no warning signs

Picks that are new since the last alert are marked **NEW**, and stocks that stopped qualifying are listed at the bottom.

**1. Set up email (Gmail, about 2 minutes).**
1. Turn on 2-Step Verification for your Google account.
2. Create an **app password** at https://myaccount.google.com/apppasswords. Google shows a 16-letter password once. Don't use your normal password.
3. In the `stock-pulse-india` folder, create `.streamlit/secrets.toml`:
   ```toml
   SMTP_USER = "you@gmail.com"
   SMTP_PASSWORD = "your 16-letter app password"
   ALERT_TO = "you@gmail.com"          # several: "a@x.com, b@y.com"
   ```
   This file is in `.gitignore`, so it is never uploaded. For other providers, also set `SMTP_HOST` and `SMTP_PORT`.

**2. Send alerts.** Pick whichever suits you:

- **From the dashboard:** open the *Email alerts* screen, adjust the criteria, check the preview, and click **Send this alert now**.
- **From the command line**, for scheduling on your own computer. `send_alerts.py` reads its settings from environment variables, not from `secrets.toml`:
  ```bash
  export SMTP_USER=you@gmail.com SMTP_PASSWORD='app password' ALERT_TO=you@gmail.com
  python send_alerts.py                 # live scan; emails only if a stock qualifies
  python send_alerts.py --dry-run       # print the email instead of sending
  python send_alerts.py --only-new      # email only when there is a new pick
  python send_alerts.py --min-prob 0.65 --min-agree 6 --exchange BSE
  ```
  To run it every weekday after the market closes, use cron on Mac or Linux, or Task Scheduler on Windows.
- **On GitHub, free, with no computer left on.** The workflow `.github/workflows/stock-pulse-alerts.yml` runs a live scan at 4:47 pm IST every weekday. It stays off until you add three repository **secrets** under *Settings → Secrets and variables → Actions*: `SMTP_USER`, `SMTP_PASSWORD` and `ALERT_TO`. To change the criteria, add **variables** on the same page: `ALERT_MIN_PROB`, `ALERT_MIN_AGREE`, `ALERT_MAX_PICKS` and `ALERT_EXCHANGE`. To try it straight away, open *Actions → Stock Pulse alerts → Run workflow*. GitHub pauses scheduled workflows in a repository that has had no activity for 60 days. Re-enable it on the Actions tab.

## Portfolio tracker

`portfolio_tracker.py` turns a list of holdings into prices, trend labels and add, sell and exit levels, for a private tracker page. This repository is public, so **never commit your holdings**: `.private/` is ignored by git for that purpose. `check_portfolio_rules.py` tests the rules on 10 years of prices. They keep decisions consistent; they don't predict.

Stock prices come from Yahoo Finance. Fund price history comes from mfapi.in, and the most recent days from AMFI's official report (`portal.amfiindia.com`), because mfapi.in can lag by several days.

```bash
python portfolio_tracker.py ../.private/holdings.json ../.private/db
```

## Project layout

```
app.py                  the Streamlit dashboard
stockpulse/universe.py  the stock list (edit to add or remove stocks)
stockpulse/data.py      price download (Yahoo Finance) and demo data
stockpulse/features.py  price & volume signals
stockpulse/model.py     the model, the time-split test and calibration
stockpulse/research.py  Yahoo figures, analysts, NSE, news, Reddit
stockpulse/screener.py  company figures, debt and shareholding from Screener.in
stockpulse/fundamentals_history.py  Screener figures as known on each past date
check_fundamentals.py   tests whether fundamentals improve the picks (see METHOD.md)
stockpulse/moneycontrol.py  Moneycontrol message-board posts, votes and summary
stockpulse/combine.py   combining the evidence into one probability
stockpulse/forecast.py  expected return and chance up over 5, 20, 30 and 60 days
check_forecast.py       tests those forecasts on real prices (see METHOD.md)
stockpulse/tracker.py   live track record: logs each day's picks, grades them later
stockpulse/pipeline.py  runs the whole scan
stockpulse/alerts.py    choosing alert picks, building and sending the email
send_alerts.py          scan + email from the command line (for scheduling)
publish_scan.py         the daily scan GitHub runs for the dashboard
stockpulse/snapshot.py  saving and loading that scan
METHOD.md               the explanation shown on the Method screen
```

## Limits

- On real NSE data (2019 to 2026) the price & volume model's top picks beat the average stock in 5 of 8 years, by a small margin. Treat its probabilities as a nudge, not a forecast.
- Fundamentals, debt and delivery were tested against 2019–2026 with `check_fundamentals.py`: over 20-day holding periods they didn't improve the picks (results in METHOD.md). News, forums, filings and analysts can't be tested (no free history). You can change every weight in the sidebar.
- Free data has gaps. Yahoo's figures for Indian stocks can be out of date, and NSE and Reddit may block frequent requests. A source that fails shows "no data" and doesn't count.
- Stock codes change after renames. Codes Yahoo doesn't recognise are skipped, so edit `stockpulse/universe.py` if a stock is missing.
- **Not investment advice.** Probabilities are estimates and can be wrong.

## Ideas for later

NSE bulk and block deals, pledged-share data (behind Screener.in's login), an AI read of filings and earnings calls, Telegram alerts.
