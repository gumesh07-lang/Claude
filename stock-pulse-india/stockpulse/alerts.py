"""Email alerts for top picks.

Settings come from environment variables (or Streamlit secrets in the app):

  SMTP_USER       the email account that sends, e.g. you@gmail.com
  SMTP_PASSWORD   for Gmail, an *app password* (not your normal password)
  ALERT_TO        who receives it; several addresses separated by commas
  SMTP_HOST       default smtp.gmail.com
  SMTP_PORT       default 587
  ALERT_FROM      default: SMTP_USER

Criteria (also adjustable in the dashboard):
  ALERT_MIN_PROB  minimum final probability, default 0.60
  ALERT_MIN_AGREE minimum number of agreeing sources, default 4
  ALERT_MAX_PICKS at most this many stocks, default 10
  ALERT_ALLOW_FLAGS  "1" to include stocks with warning signs (default: excluded)
"""
from __future__ import annotations

import html
import json
import os
import smtplib
import ssl
from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import pandas as pd

def state_file() -> Path:
    """Where the last alert's picks are remembered (so new ones can be marked)."""
    return Path(os.environ.get("ALERT_STATE_FILE") or Path.home() / ".stock-pulse-india" / "last_alert.json")


@dataclass
class AlertCriteria:
    min_prob: float = 0.60
    min_agree: int = 4
    max_picks: int = 10
    allow_flags: bool = False

    @classmethod
    def from_env(cls, env=os.environ) -> "AlertCriteria":
        return cls(
            min_prob=float(env.get("ALERT_MIN_PROB", 0.60)),
            min_agree=int(env.get("ALERT_MIN_AGREE", 4)),
            max_picks=int(env.get("ALERT_MAX_PICKS", 10)),
            allow_flags=env.get("ALERT_ALLOW_FLAGS", "0").lower() in ("1", "true", "yes"),
        )


@dataclass
class EmailSettings:
    host: str
    port: int
    user: str
    password: str
    to: list[str]
    sender: str

    @classmethod
    def from_env(cls, env=os.environ) -> "EmailSettings":
        missing = [k for k in ("SMTP_USER", "SMTP_PASSWORD", "ALERT_TO") if not env.get(k)]
        if missing:
            raise ValueError("Email is not set up. Missing: " + ", ".join(missing)
                             + ". See 'Email alerts' in the README.")
        return cls(
            host=env.get("SMTP_HOST", "smtp.gmail.com"),
            port=int(env.get("SMTP_PORT", 587)),
            user=env["SMTP_USER"],
            password=env["SMTP_PASSWORD"],
            to=[a.strip() for a in env["ALERT_TO"].split(",") if a.strip()],
            sender=env.get("ALERT_FROM") or env["SMTP_USER"],
        )


def select_picks(table: pd.DataFrame, criteria: AlertCriteria) -> pd.DataFrame:
    """Researched stocks that pass the criteria, best first (table is already ranked)."""
    t = table[table["researched"]]
    t = t[(t["p_final"] >= criteria.min_prob) & (t["agree_count"] >= criteria.min_agree)]
    if not criteria.allow_flags:
        t = t[t["red_flags"].map(len) == 0]
    return t.head(criteria.max_picks).reset_index(drop=True)


def load_previous(path: Path | None = None) -> set[str]:
    path = path or state_file()
    try:
        return set(json.loads(path.read_text())["symbols"])
    except (OSError, ValueError, KeyError):
        return set()


def save_sent(symbols: list[str], path: Path | None = None) -> None:
    path = path or state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"symbols": symbols, "sent_at": datetime.now().isoformat()}))


def build_email(picks: pd.DataFrame, base_rate: float, as_of: pd.Timestamp, exchange: str,
                horizon: int, mode: str, criteria: AlertCriteria,
                previous: set[str] | None = None) -> tuple[str, str, str]:
    """Returns (subject, plain text, html)."""
    previous = previous or set()
    new = [s for s in picks["symbol"] if s not in previous]
    dropped = sorted(previous - set(picks["symbol"]))
    demo = mode != "live"
    tag = "[DEMO] " if demo else ""
    if len(picks):
        lead = picks.iloc[0]
        subject = (f"{tag}Stock Pulse India: {len(picks)} top pick{'s' * (len(picks) != 1)}"
                   f"{f', {len(new)} new' if previous and new else ''} · {lead['symbol']} {lead['p_final']:.0%}")
    else:
        subject = f"{tag}Stock Pulse India: no stocks met your alert criteria today"

    intro = (f"{exchange} scan, data up to {as_of:%d %b %Y}. Probability that the price is higher in "
             f"{horizon} trading days; the average stock is {base_rate:.0%}.")
    rule = (f"Criteria: probability at least {criteria.min_prob:.0%}, at least {criteria.min_agree} "
            f"counted sources agreeing{'' if criteria.allow_flags else ', no warning signs'}.")

    lines = [subject, "", intro, rule, ""]
    if demo:
        lines.insert(2, "DEMO MODE: this uses made-up data, not real prices.\n")
    for i, r in picks.iterrows():
        mark = " (NEW)" if previous and r["symbol"] in new else ""
        lines.append(f"{i + 1}. {r['symbol']}{mark} – {r['company']} ({r['sector']})")
        lines.append(f"   Probability {r['p_final']:.0%} ({r['edge']:+.0%} vs average) · heat {r['heat']:.0f}/100 · "
                     f"{r['agree_count']}/{r['sources_available']} sources agree · price ₹{r['close']:,.2f} · "
                     f"1-month {r['ret_20d']:+.1%}")
        if r["red_flags"]:
            lines.append(f"   Warning: {'; '.join(r['red_flags'])}")
        if isinstance(r.get("cautions"), list) and r["cautions"]:
            lines.append(f"   Caution: {'; '.join(r['cautions'])}")
    if not len(picks):
        lines.append("No stock passed the criteria. That is normal on weak days; try lowering them in the dashboard.")
    if dropped:
        lines += ["", "No longer qualifying since the last alert: " + ", ".join(dropped)]
    lines += ["", "Not investment advice. Probabilities are estimates and can be wrong."]
    text = "\n".join(lines)

    e = html.escape
    rows = []
    for i, r in picks.iterrows():
        badge = ('<span style="background:#0f766e;color:#fff;border-radius:4px;padding:1px 6px;'
                 'font-size:11px;margin-left:6px">NEW</span>') if previous and r["symbol"] in new else ""
        flags = (f'<div style="color:#b91c1c;font-size:12px">⚠ {e("; ".join(r["red_flags"]))}</div>'
                 if r["red_flags"] else "")
        if isinstance(r.get("cautions"), list) and r["cautions"]:
            flags += f'<div style="color:#b45309;font-size:12px">Caution: {e("; ".join(r["cautions"]))}</div>'
        bar = int(round(r["p_final"] * 100))
        rows.append(f"""
<tr style="border-bottom:1px solid #e5e7eb">
  <td style="padding:8px 6px;color:#6b7280">{i + 1}</td>
  <td style="padding:8px 6px"><b>{e(r['symbol'])}</b>{badge}<div style="font-size:12px;color:#6b7280">{e(str(r['company']))} · {e(str(r['sector']))}</div>{flags}</td>
  <td style="padding:8px 6px;min-width:120px"><b>{r['p_final']:.0%}</b> <span style="color:{'#047857' if r['edge'] >= 0 else '#b91c1c'};font-size:12px">{r['edge']:+.0%}</span>
    <div style="background:#e5e7eb;height:6px;border-radius:3px"><div style="background:#0f766e;width:{bar}%;height:6px;border-radius:3px"></div></div></td>
  <td style="padding:8px 6px;text-align:center">{r['heat']:.0f}</td>
  <td style="padding:8px 6px;text-align:center">{r['agree_count']}/{r['sources_available']}</td>
  <td style="padding:8px 6px;text-align:right">₹{r['close']:,.2f}<div style="font-size:12px;color:{'#047857' if r['ret_20d'] >= 0 else '#b91c1c'}">{r['ret_20d']:+.1%} 1m</div></td>
</tr>""")
    table_html = (f"""
<table style="border-collapse:collapse;width:100%;font-size:14px">
  <tr style="text-align:left;color:#6b7280;font-size:12px;border-bottom:2px solid #d1d5db">
    <th style="padding:6px">#</th><th style="padding:6px">Stock</th><th style="padding:6px">Probability</th>
    <th style="padding:6px">Heat</th><th style="padding:6px">Sources</th><th style="padding:6px;text-align:right">Price</th></tr>
  {''.join(rows)}
</table>""" if len(picks) else
        "<p>No stock passed the criteria. That is normal on weak days; try lowering them in the dashboard.</p>")
    demo_html = ('<p style="background:#fef3c7;padding:8px 12px;border-radius:6px"><b>Demo mode:</b> '
                 'this uses made-up data, not real prices.</p>') if demo else ""
    dropped_html = (f'<p style="font-size:13px;color:#6b7280">No longer qualifying since the last alert: '
                    f'{e(", ".join(dropped))}</p>') if dropped else ""
    body = f"""<!DOCTYPE html><html><body style="font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#111827;max-width:720px;margin:auto;padding:16px">
<h2 style="margin:0 0 4px">📈 Stock Pulse India</h2>
{demo_html}
<p style="margin:4px 0;color:#374151">{e(intro)}</p>
<p style="margin:4px 0 14px;font-size:13px;color:#6b7280">{e(rule)}</p>
{table_html}
{dropped_html}
<p style="font-size:12px;color:#9ca3af;margin-top:18px">Heat = how hot it is right now (0-100). Sources = of 8 (price model, company figures, debt, analysts, delivery %, filings, news, forums), how many are bullish.<br>Not investment advice. Probabilities are estimates and can be wrong.</p>
</body></html>"""
    return subject, text, body


def send_email(settings: EmailSettings, subject: str, text: str, html_body: str) -> None:
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, settings.sender, ", ".join(settings.to)
    msg.set_content(text)
    msg.add_alternative(html_body, subtype="html")
    ctx = ssl.create_default_context()
    if settings.port == 465:
        with smtplib.SMTP_SSL(settings.host, settings.port, context=ctx, timeout=30) as s:
            s.login(settings.user, settings.password)
            s.send_message(msg)
    else:
        with smtplib.SMTP(settings.host, settings.port, timeout=30) as s:
            s.starttls(context=ctx)
            s.login(settings.user, settings.password)
            s.send_message(msg)
