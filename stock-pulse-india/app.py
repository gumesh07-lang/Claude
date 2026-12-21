"""Stock Pulse India dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import os

from stockpulse import alerts, forecast, snapshot, tracker
from stockpulse.combine import DEFAULT_WEIGHTS, RED_FLAG_PENALTY, combine_all, combine_one
from stockpulse.features import FEATURE_LABELS
from stockpulse.pipeline import run_scan
from stockpulse.research import SOURCE_LABELS, SOURCES

IST = timezone(timedelta(hours=5, minutes=30))  # fixed offset: works on Windows without tzdata

st.set_page_config(page_title="Stock Pulse India", page_icon="📈", layout="wide")

# Make settings in .streamlit/secrets.toml (Reddit keys, email) visible to the scan code.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float)):
            os.environ.setdefault(_k, str(_v))
except Exception:  # noqa: BLE001 - no secrets file
    pass


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_scan(mode: str, exchange: str, top_k: int, horizon: int):
    bar = st.progress(0.0, "Starting…")
    res = run_scan(mode, exchange, top_k, horizon, progress=lambda f, m: bar.progress(min(f, 1.0), m))
    bar.empty()
    return res


@st.cache_data(ttl=30 * 60, show_spinner="Loading today's scan…")
def published_scan(exchange: str, horizon: int, top_k: int):
    """The scan GitHub runs each weekday, if it matches these settings (None if not)."""
    return snapshot.fetch(exchange, horizon, top_k)


@st.cache_data(ttl=30 * 60, show_spinner="Loading the track record…")
def pick_log():
    return tracker.load(tracker.url())


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📈 Stock Pulse India")
mode_label = st.sidebar.radio("Data", ["Demo (made-up data)", "Live"], index=1,
                              help="Live downloads from Yahoo Finance, NSE, Google News and Reddit. "
                                   "Demo works offline so you can explore the screens.")
mode = "live" if mode_label == "Live" else "demo"
exchange = st.sidebar.radio("Exchange", ["NSE", "BSE"], horizontal=True)
horizon = st.sidebar.select_slider("Look-ahead (trading days)", [5, 10, 20, 40, 60], value=20,
                                   help="'Likely to rise' means higher than today after this many trading days.")
top_k = st.sidebar.slider("Stocks to research in depth", 10, 60, 30, step=5)
page = st.sidebar.radio("Screen", ["Top picks", "Deep dive", "Backtest", "Track record", "Email alerts", "Method"])

with st.sidebar.expander("Source weights", expanded=False):
    st.caption("How strongly each source nudges the probability. 0 = ignore (a source at 0 is "
               "still shown, but doesn't count towards 'sources agreeing'). Company figures and debt "
               "are 0 by default: in testing they made the picks worse (see Method).")
    weights = {s: st.slider(SOURCE_LABELS[s], 0.0, 2.0, DEFAULT_WEIGHTS[s], 0.1, key=f"w_{s}")
               for s in DEFAULT_WEIGHTS}
    penalty = st.slider("Penalty per warning sign", 0.0, 1.0, RED_FLAG_PENALTY, 0.05)

if st.sidebar.button("🔄 Re-run scan", help="Run a fresh scan here instead of using the daily one. "
                                             "Takes several minutes, longer on Streamlit Cloud."):
    cached_scan.clear()
    st.session_state["fresh"] = True

saved = None
if mode == "live" and not st.session_state.get("fresh"):
    saved = published_scan(exchange, horizon, top_k)
try:
    if saved:
        saved_at, scan = saved
    else:
        if mode == "live":
            st.info("Running a full live scan: this takes a few minutes. The daily scan only covers "
                    f"the default settings (look-ahead {snapshot.DEFAULT_HORIZON} days, "
                    f"{snapshot.DEFAULT_TOP_K} stocks researched).")
        scan = cached_scan(mode, exchange, top_k, horizon)
except Exception as e:  # noqa: BLE001
    st.error(f"The scan failed: {e}")
    st.stop()

base = scan.avg_prob  # today's average stock, same scale as the probabilities
table = combine_all(scan.scores, base, scan.research, weights, penalty)

if mode == "demo":
    st.warning("**Demo mode:** prices, news and company figures are made up. Switch to *Live* in the sidebar for real data.")
st.sidebar.caption(f"Data up to {scan.as_of:%d %b %Y} · {len(scan.scores)} stocks"
                   + (f" · {len(scan.skipped)} skipped" if scan.skipped else ""))
if saved:
    ist = saved[0].astimezone(IST)
    st.sidebar.caption(f"From the daily scan run {ist:%d %b, %H:%M} IST.")
st.sidebar.caption("Not investment advice. Probabilities are estimates and can be wrong.")


def pct(x):
    return "–" if pd.isna(x) else f"{x:.0%}"


FC_HORIZONS = [h for h in forecast.HORIZONS if f"exp_ret_{h}" in table.columns]


def forecast_columns(df: pd.DataFrame) -> dict:
    """'Expected 5 days' -> '+1.2% (56%)' for each forecast period in the scan."""
    return {f"{forecast.label(h)}: exp. return (chance up)": [
        forecast.cell(e, p) for e, p in zip(df[f"exp_ret_{h}"], df[f"p_up_{h}"])] for h in FC_HORIZONS}


FC_HELP = ("Expected return over the period in trading days, and in brackets the chance the price is "
           "higher at the end. See the Backtest page for how accurate these have been.")


# ---------------------------------------------------------------- pages
if page == "Top picks":
    st.title("Top picks")
    st.caption(f"Probability that the price is higher in {horizon} trading days. "
               f"The average stock's probability is **{base:.0%}**.")
    res = table[table["researched"]]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks scanned", len(table))
    c2.metric("Researched in depth", len(res))
    c3.metric("Beat the average", int((res["edge"] > 0).sum()))
    c4.metric("With warning signs", int(res["red_flags"].map(len).gt(0).sum()))

    fig = px.scatter(res, x="heat", y="p_final", size=res["agree_count"].clip(lower=1),
                     color="sector", hover_name="company",
                     hover_data={"symbol": True, "p_final": ":.0%", "heat": ":.0f", "agree_count": True},
                     labels={"heat": "Heat right now (0-100)", "p_final": "Probability of rising"})
    fig.add_hline(y=base, line_dash="dot", annotation_text="average stock")
    fig.add_vline(x=50, line_dash="dot")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(height=480, legend_title_text="Sector")
    st.plotly_chart(fig, width="stretch")
    st.caption("Top-right = hot now **and** likely to rise. Bubble size = number of sources that agree.")

    st.subheader("Which sources agree")
    grid = res.set_index("symbol")[[f"vote_{s}" for s in SOURCES]].head(25)
    grid.columns = [SOURCE_LABELS[s] for s in SOURCES]
    hm = go.Figure(go.Heatmap(z=grid.values, x=grid.columns, y=grid.index, zmin=-1, zmax=1,
                              colorscale="RdYlGn", colorbar_title="bearish ↔ bullish",
                              hovertemplate="%{y} · %{x}: %{z:.2f}<extra></extra>"))
    hm.update_layout(height=26 * len(grid) + 120, yaxis_autorange="reversed", margin=dict(t=20))
    st.plotly_chart(hm, width="stretch")
    st.caption("Grey/blank = no data from that source.")

    st.subheader("Ranking")
    show = pd.DataFrame({
        "Symbol": res["symbol"], "Company": res["company"], "Sector": res["sector"],
        "Price": res["close"].round(2), "Heat": res["heat"],
        "Model probability": res["p_technical"], "Final probability": res["p_final"],
        "vs average": res["edge"], "Sources agreeing": res["agree_count"].astype(str) + " / "
        + res["sources_available"].astype(str),
        "Warning signs": res["red_flags"].map(lambda f: "; ".join(f) if f else ""),
        "Cautions": res["cautions"].map(lambda f: "; ".join(f) if isinstance(f, list) else "")
        if "cautions" in res else "",
        "Business quality": res["quality"],
        "1-month return": res["ret_20d"], "Volume vs 50-day": res["vol_ratio_5_50"],
    })
    fc_cols = forecast_columns(res)
    for i, (name, vals) in enumerate(fc_cols.items()):
        show.insert(7 + i, name, vals)
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        **{name: st.column_config.TextColumn(name, help=FC_HELP) for name in fc_cols},
        "Model probability": st.column_config.NumberColumn(format="percent"),
        "Final probability": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "vs average": st.column_config.NumberColumn(format="percent"),
        "Business quality": st.column_config.ProgressColumn(
            format="%.0f", min_value=0, max_value=100,
            help="0-100 from company figures and debt (Screener.in). For long-term holders: it does not "
                 "move the probability, because over 20-120 days these figures didn't improve the picks "
                 "in testing (see Method)."),
        "1-month return": st.column_config.NumberColumn(format="percent"),
        "Volume vs 50-day": st.column_config.NumberColumn(format="%.1fx"),
    })
    if FC_HORIZONS:
        st.caption("**Expected return (chance up)**: e.g. +2.1% (58%) means the models expect about +2.1% "
                   "on average over that many trading days, with a 58% chance the price is higher at the end. "
                   "Even a good forecast is often wrong for a single stock; see the Backtest page.")
    st.download_button("⬇️ Download CSV", show.to_csv(index=False).encode(),
                       f"stock-pulse-{exchange}-{scan.as_of:%Y%m%d}.csv", "text/csv")

    with st.expander("All scanned stocks (price & volume model only)"):
        rest = table.sort_values("p_technical", ascending=False)
        rest = pd.DataFrame({"Symbol": rest["symbol"], "Company": rest["company"], "Sector": rest["sector"],
                             "Heat": rest["heat"], "Model probability": rest["p_technical"],
                             **forecast_columns(rest)})
        st.dataframe(rest, hide_index=True, width="stretch",
                     column_config={"Model probability": st.column_config.NumberColumn(format="percent")})

elif page == "Deep dive":
    st.title("Deep dive")
    options = list(table["symbol"])
    sym = st.selectbox("Stock", options, format_func=lambda s: f"{s} · {table.set_index('symbol').loc[s, 'company']}")
    row = table.set_index("symbol").loc[sym]
    research = scan.research.get(sym, {})
    tech_notes = row.get("cautions")
    combo = combine_one(row["p_technical"], base, research, weights, penalty, scan.prob_spread,
                        tech_notes if isinstance(tech_notes, list) else None)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final probability", pct(combo["p_final"]), f"{combo['edge']:+.1%} vs average")
    c2.metric("Model probability", pct(row["p_technical"]))
    c3.metric("Heat", f"{row['heat']:.0f} / 100")
    c4.metric("Sources agreeing", f"{combo['agree_count']} / {combo['sources_available']}")
    if not pd.isna(combo["quality"]):
        st.caption(f"**Business quality: {combo['quality']:.0f} / 100** (company figures and debt; "
                   "information for long-term holders, not part of the probability).")
    if FC_HORIZONS:
        cols = st.columns(len(FC_HORIZONS))
        for c, h in zip(cols, FC_HORIZONS):
            e, p = row[f"exp_ret_{h}"], row[f"p_up_{h}"]
            c.metric(f"Expected, {forecast.label(h)}", "–" if pd.isna(e) else f"{e:+.1%}",
                     None if pd.isna(p) else f"{p:.0%} chance up", delta_color="off", help=FC_HELP)
    for f in combo["red_flags"]:
        st.error(f"⚠️ {f}")
    for f in combo["cautions"]:
        st.warning(f"Caution: {f}")
    if not research:
        st.info("Not in the researched shortlist: only the price & volume model applies. "
                "Raise 'Stocks to research in depth' in the sidebar to include it.")

    df = scan.prices[sym].tail(260)
    fig = go.Figure()
    fig.add_candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price")
    for n, col in [(50, "#1f77b4"), (200, "#ff7f0e")]:
        fig.add_scatter(x=df.index, y=scan.prices[sym]["Close"].rolling(n).mean().tail(260),
                        name=f"{n}-day avg", line=dict(width=1.2, color=col))
    fig.add_bar(x=df.index, y=df["Volume"], name="Volume", yaxis="y2", marker_color="rgba(120,120,120,.35)")
    fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(t=20),
                      yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, df["Volume"].max() * 4]))
    st.plotly_chart(fig, width="stretch")

    # Waterfall: how each source moved the probability
    steps, labels, p = [], [], row["p_technical"]
    x = np.log(p / (1 - p))
    labels.append("Price & volume model"); steps.append(p)
    for s in DEFAULT_WEIGHTS:
        if s in combo["contributions"] and combo["contributions"][s] != 0:
            new_p = 1 / (1 + np.exp(-(x + combo["contributions"][s])))
            labels.append(SOURCE_LABELS[s]); steps.append(new_p - 1 / (1 + np.exp(-x)))
            x += combo["contributions"][s]
    if combo["red_flags"]:
        new_x = x - penalty * len(combo["red_flags"])
        labels.append("Warning signs"); steps.append(1 / (1 + np.exp(-new_x)) - 1 / (1 + np.exp(-x)))
    wf = go.Figure(go.Waterfall(x=labels + ["Final"], y=steps + [None],
                                measure=["absolute"] + ["relative"] * (len(steps) - 1) + ["total"],
                                text=[f"{v:+.1%}" if i else f"{v:.0%}" for i, v in enumerate(steps)] + [pct(combo["p_final"])],
                                textposition="outside"))
    wf.update_yaxes(tickformat=".0%", range=[max(0, min(np.cumsum(steps)) - .1), min(1, max(np.cumsum(steps)) + .1)])
    wf.update_layout(height=380, title="How each source moved the probability", margin=dict(t=50))
    st.plotly_chart(wf, width="stretch")

    st.subheader("Price & volume signals")
    sig = pd.DataFrame({"Signal": [FEATURE_LABELS[k] for k in FEATURE_LABELS],
                        "Value": [row.get(k, np.nan) for k in FEATURE_LABELS]})
    st.dataframe(sig, hide_index=True, width="stretch",
                 column_config={"Value": st.column_config.NumberColumn(format="%.3f")})

    if research:
        st.subheader("Research sources")
        cols = st.columns(2)
        for i, s in enumerate([s for s in SOURCES if s in research]):
            r = research[s]
            with cols[i % 2].container(border=True):
                head = f"**{SOURCE_LABELS[s]}**"
                if r.confidence > 0:
                    head += f" · score {r.score:+.2f} · confidence {r.confidence:.0%}"
                else:
                    head += f" · no data ({r.error or 'unavailable'})"
                st.markdown(head)
                for k, v in r.details.items():
                    if k == "headlines":
                        for h in v:
                            st.markdown(f"- {h}")
                    else:
                        st.markdown(f"{k}: **{v}**")
                for f in r.red_flags:
                    st.markdown(f":red[⚠️ {f}]")
                for f in getattr(r, "cautions", []) or []:
                    st.markdown(f":orange[Caution: {f}]")

elif page == "Backtest":
    rep = scan.report
    st.title("How accurate has the model been?")
    n_years = len(rep.yearly)
    st.caption(f"Tested year by year from {rep.test_start:%b %Y} to {rep.test_end:%b %Y}: each year the model "
               "was trained only on data from before that year, so every test is on a period it never saw. "
               "Only the price & volume model can be tested this way; the research nudges are judgment.")
    if n_years:
        wins = int(rep.yearly["Top picks beat all"].sum())
        st.info(f"**Verdict:** the model's top picks beat the average stock in **{wins} of {n_years}** test years. "
                "A small, real edge is the best anyone gets from price data; expect losing years.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ranking skill (AUC)", f"{rep.auc:.3f}", help="0.5 = coin flip, 1.0 = perfect. 0.52-0.56 is typical for real stock signals.")
    c2.metric("Rose, all stocks", pct(rep.base_rate))
    c3.metric("Rose, model's top 10%", pct(rep.top_decile_hit_rate),
              f"{rep.top_decile_hit_rate - rep.base_rate:+.1%}")
    c4.metric(f"Avg {horizon}-day return, top picks vs all",
              f"{rep.top_n_avg_return:.2%}", f"{rep.top_n_avg_return - rep.universe_avg_return:+.2%} vs all")

    if not rep.equity_curve.empty:
        eq = rep.equity_curve.melt(id_vars="date", value_vars=["Model top picks", "All stocks (equal weight)"],
                                   var_name="Strategy", value_name="Growth of ₹1")
        st.plotly_chart(px.line(eq, x="date", y="Growth of ₹1", color="Strategy",
                                title=f"Buy the top 10 every {horizon} days (before costs and taxes)"),
                        width="stretch")

    if n_years:
        st.subheader("Year by year")
        st.dataframe(rep.yearly, hide_index=True, width="stretch", column_config={
            "Ranking skill (AUC)": st.column_config.NumberColumn(format="%.3f"),
            "Top picks avg return": st.column_config.NumberColumn(format="percent"),
            "All stocks avg return": st.column_config.NumberColumn(format="percent"),
            "Top picks rose": st.column_config.NumberColumn(format="percent"),
            "All stocks rose": st.column_config.NumberColumn(format="percent"),
            "Top picks beat all": st.column_config.CheckboxColumn(),
        })
        st.caption(f"Returns are averages per {horizon}-day holding period, top 10 picks against all stocks.")

    l, r = st.columns(2)
    cal = rep.calibration
    cf = go.Figure()
    lo_hi = [float(min(cal["predicted"].min(), cal["actual"].min())) - .02,
             float(max(cal["predicted"].max(), cal["actual"].max())) + .02]
    cf.add_scatter(x=lo_hi, y=lo_hi, mode="lines", line_dash="dot", name="Perfect")
    cf.add_scatter(x=cal["predicted"], y=cal["actual"], mode="markers+lines", name="Model",
                   marker_size=np.sqrt(cal["count"]).clip(6, 30), text=cal["count"],
                   hovertemplate="predicted %{x:.0%}, actual %{y:.0%} (%{text} cases)<extra></extra>")
    cf.update_layout(title="Does 60% mean 60%?", xaxis_title="Predicted", yaxis_title="Actually rose",
                     xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    l.plotly_chart(cf, width="stretch")
    imp = rep.importance.head(12).rename(index=FEATURE_LABELS)[::-1]
    r.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", title="What the model relies on",
                          labels={"x": "Importance", "y": ""}), width="stretch")

    fr = getattr(scan, "forecast", None)
    if fr is not None and not fr.summary.empty:
        st.subheader("Expected-return forecasts (5, 20, 30, 60 days)")
        st.caption("Tested the same way, on years the models never saw. **Rank correlation** shows whether "
                   "stocks forecast to do better really did (0 = no skill; 0.03-0.08 is useful for stocks). "
                   "**Top 10 by expected return** buys the 10 highest forecasts every 20 days and holds "
                   "for the period. Compare *Avg predicted* with what the top 10 actually returned.")
        st.dataframe(fr.summary, hide_index=True, width="stretch", column_config={
            "Chance of rising: skill (AUC)": st.column_config.NumberColumn(format="%.3f"),
            "Expected return: rank correlation": st.column_config.NumberColumn(format="%.3f"),
            "Top 10 by expected return": st.column_config.NumberColumn(format="percent"),
            "All stocks": st.column_config.NumberColumn(format="percent"),
            "Avg predicted (top 10)": st.column_config.NumberColumn(format="percent"),
            "Top 10 rose": st.column_config.NumberColumn(format="percent"),
            "Avg chance shown (top 10)": st.column_config.NumberColumn(format="percent"),
        })
        if fr.calibration:
            h = st.selectbox("Forecast check for", list(fr.calibration), format_func=forecast.label)
            cal = fr.calibration[h]
            ff = go.Figure()
            ff.add_bar(x=cal["bucket"], y=cal["predicted"], name="Forecast (average)")
            ff.add_bar(x=cal["bucket"], y=cal["actual"], name="What happened (average)")
            ff.update_layout(barmode="group", yaxis_tickformat=".1%", xaxis_title="Stocks grouped by forecast",
                             title=f"{forecast.label(h)}: forecast vs actual return", height=380)
            st.plotly_chart(ff, width="stretch")

elif page == "Email alerts":
    st.title("Email alerts")
    st.caption("Get the top picks by email. Send one now from here, or schedule `send_alerts.py` "
               "to run every day (see the README).")

    # Settings: Streamlit secrets (.streamlit/secrets.toml) first, then environment variables.
    env = dict(os.environ)
    try:
        env.update({k: str(v) for k, v in st.secrets.items() if isinstance(v, (str, int, float))})
    except Exception:  # noqa: BLE001 - no secrets file
        pass
    default = alerts.AlertCriteria.from_env(env)
    c1, c2, c3, c4 = st.columns(4)
    crit = alerts.AlertCriteria(
        min_prob=c1.slider("Minimum probability", 0.50, 0.85, default.min_prob, 0.01, format="%.2f"),
        min_agree=c2.slider("Sources agreeing", 0, 8, default.min_agree),
        max_picks=c3.slider("At most", 1, 30, default.max_picks),
        allow_flags=c4.toggle("Include stocks with warning signs", default.allow_flags),
    )
    picks = alerts.select_picks(table, crit)
    previous = alerts.load_previous()
    subject, text, body = alerts.build_email(picks, base, scan.as_of, exchange, horizon, mode, crit, previous)

    try:
        settings = alerts.EmailSettings.from_env(env)
        st.success(f"Email is set up: sending from **{settings.sender}** to **{', '.join(settings.to)}**.")
        if st.button(f"✉️ Send this alert now ({len(picks)} pick{'s' * (len(picks) != 1)})", type="primary"):
            try:
                alerts.send_email(settings, subject, text, body)
                alerts.save_sent(list(picks["symbol"]))
                st.toast("Alert sent")
                st.success("Sent. Check your inbox (and spam folder the first time).")
            except Exception as e:  # noqa: BLE001
                st.error(f"Sending failed: {e}")
    except ValueError as e:
        st.info(f"{e}")
        with st.expander("How to set up email (2 minutes, Gmail)", expanded=True):
            st.markdown(
                "1. Turn on 2-Step Verification for your Google account.\n"
                "2. Create an **app password** at https://myaccount.google.com/apppasswords "
                "(name it *Stock Pulse*). Google shows a 16-letter password once.\n"
                "3. In the `stock-pulse-india` folder, create `.streamlit/secrets.toml` containing:\n"
                "```toml\nSMTP_USER = \"you@gmail.com\"\nSMTP_PASSWORD = \"your 16-letter app password\"\n"
                "ALERT_TO = \"you@gmail.com\"\n```\n"
                "4. Restart the dashboard. This file is never uploaded to GitHub (it's in `.gitignore`).")

    st.subheader("Preview")
    st.markdown(f"**Subject:** {subject}")
    st.html(body)

elif page == "Track record":
    st.title("Track record: real results of past picks")
    st.caption("Every evening the daily scan saves its picks and forecasts for every stock it scanned. "
               "Once enough trading days have passed, each is graded against real prices: bought at the "
               "**next morning's open**, sold at the close 5, 20, 30 or 60 trading days later. Before costs "
               "and taxes. Unlike the Backtest, these are picks made before anyone knew the outcome. The log "
               "is on the `pick-log` branch on GitHub, where nothing is rewritten.")
    log = pick_log()
    if log is None or log.empty:
        st.info("No picks logged yet. The first are saved by the next daily scan (weekdays around 6:15 pm IST).")
    else:
        mine = log[log["exchange"] == exchange]
        days = sorted(mine["as_of"].unique())
        c1, c2, c3 = st.columns(3)
        c1.metric("Scan days logged", len(days))
        c2.metric("First logged", days[0] if days else "–")
        c3.metric("Latest", days[-1] if days else "–")
        summ = tracker.summary(mine)
        graded = summ[summ["Days graded"] > 0] if not summ.empty else summ
        if graded.empty:
            msg = "No picks are old enough to grade yet."
            if days:
                first = pd.Timestamp(days[0]) + pd.offsets.BDay(6)
                msg += (f" The first 5-day results arrive about {first:%d %b %Y}; "
                        "20-day results about four weeks after the first scan.")
            st.info(msg)
        else:
            st.subheader(f"{exchange}: top 10 against all scanned stocks")
            st.dataframe(graded.drop(columns=["Exchange"]), hide_index=True, width="stretch", column_config={
                **{c: st.column_config.NumberColumn(format="percent") for c in
                   ["Top 10 avg return", "All stocks avg return", "Edge", "Days top 10 beat all", "Top 10 rose",
                    "Chance up shown (top 10)", "Forecast (top 10)"]},
                "Forecast rank correlation": st.column_config.NumberColumn(format="%.3f"),
            })
            st.caption("**Edge** = top 10 minus all stocks, averaged over scan days. Compare **Top 10 rose** with "
                       "**Chance up shown**, and **Forecast** with **Top 10 avg return**, to see whether the "
                       "numbers on Top picks held up. A few weeks of results is mostly luck; judge after several months.")
            h = st.selectbox("Holding period for the chart", [hh for hh in forecast.HORIZONS
                             if (graded["Period"] == forecast.label(hh)).any()], format_func=forecast.label)
            d = tracker.daily(mine, h)
            if not d.empty:
                d["Edge"] = d["Top 10"] - d["All stocks"]
                fig = px.bar(d, x="as_of", y="Edge", color=d["Edge"] > 0,
                             color_discrete_map={True: "#2ca02c", False: "#d62728"},
                             labels={"as_of": "Scan date", "Edge": f"Top 10 minus all stocks, {h} days"})
                fig.update_layout(showlegend=False, yaxis_tickformat=".1%", height=360)
                st.plotly_chart(fig, width="stretch")
        st.subheader(f"Latest picks ({days[-1] if days else '–'})")
        latest = mine[(mine["as_of"] == days[-1]) & mine["top10"].astype(bool)].sort_values("rank") if days else mine.head(0)
        show = pd.DataFrame({"Rank": latest["rank"].astype("Int64"), "Symbol": latest["symbol"],
                             "Final probability": latest["p_final"],
                             **{f"{forecast.label(hh)} so far": latest[f"ret_{hh}"] for hh in forecast.HORIZONS}})
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "Final probability": st.column_config.NumberColumn(format="percent"),
            **{f"{forecast.label(hh)} so far": st.column_config.NumberColumn(format="percent")
               for hh in forecast.HORIZONS}})
        st.download_button("⬇️ Download the full pick log", log.to_csv(index=False).encode(),
                           "stock-pulse-pick-log.csv", "text/csv")

else:
    st.title("Method")
    st.markdown((Path(__file__).parent / "METHOD.md").read_text(encoding="utf-8"))
