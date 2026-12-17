import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockpulse import alerts  # noqa: E402


def _table():
    rows = [
        ("AAA", 0.72, 6, [], True), ("BBB", 0.66, 5, ["Fraud / scam allegation"], True),
        ("CCC", 0.64, 3, [], True), ("DDD", 0.58, 7, [], True), ("EEE", 0.61, 5, [], True),
        ("FFF", 0.80, 8, [], False),  # not researched: never alerted
    ]
    return pd.DataFrame([{
        "symbol": s, "company": f"{s} <Ltd>", "sector": "IT", "p_final": p, "edge": p - 0.5,
        "agree_count": a, "sources_available": 8, "red_flags": f, "researched": r,
        "heat": 70.0, "close": 1234.5, "ret_20d": 0.05,
    } for s, p, a, f, r in rows])


def test_select_picks_applies_all_criteria():
    picks = alerts.select_picks(_table(), alerts.AlertCriteria(0.60, 5, 10, False))
    assert list(picks["symbol"]) == ["AAA", "EEE"]
    with_flags = alerts.select_picks(_table(), alerts.AlertCriteria(0.60, 5, 10, True))
    assert list(with_flags["symbol"]) == ["AAA", "BBB", "EEE"]
    assert len(alerts.select_picks(_table(), alerts.AlertCriteria(0.5, 0, 2, True))) == 2


def test_email_marks_new_and_dropped_and_escapes_html():
    crit = alerts.AlertCriteria(0.60, 5, 10, False)
    picks = alerts.select_picks(_table(), crit)
    subject, text, body = alerts.build_email(picks, 0.5, pd.Timestamp("2026-12-17"), "NSE", 20,
                                             "live", crit, previous={"AAA", "ZZZ"})
    assert "2 top picks, 1 new" in subject and not subject.startswith("[DEMO]")
    assert "EEE (NEW)" in text and "AAA (NEW)" not in text
    assert "No longer qualifying since the last alert: ZZZ" in text
    assert "AAA &lt;Ltd&gt;" in body and "<Ltd>" not in body


def test_demo_and_empty_email():
    crit = alerts.AlertCriteria(0.99, 8, 10, False)
    picks = alerts.select_picks(_table(), crit)
    subject, text, _ = alerts.build_email(picks, 0.5, pd.Timestamp("2026-12-17"), "BSE", 20, "demo", crit)
    assert subject.startswith("[DEMO]") and "no stocks met" in subject
    assert "made-up data" in text


def test_settings_from_env():
    with pytest.raises(ValueError, match="SMTP_PASSWORD"):
        alerts.EmailSettings.from_env({"SMTP_USER": "a@b.c", "ALERT_TO": "x@y.z"})
    s = alerts.EmailSettings.from_env({"SMTP_USER": "a@b.c", "SMTP_PASSWORD": "p",
                                       "ALERT_TO": "x@y.z, w@y.z"})
    assert s.to == ["x@y.z", "w@y.z"] and s.host == "smtp.gmail.com" and s.port == 587
    c = alerts.AlertCriteria.from_env({"ALERT_MIN_PROB": "0.7", "ALERT_ALLOW_FLAGS": "yes"})
    assert c.min_prob == 0.7 and c.allow_flags


def test_send_email_uses_starttls_and_login():
    s = alerts.EmailSettings("smtp.example.com", 587, "u@example.com", "pw", ["t@example.com"], "u@example.com")
    with mock.patch("smtplib.SMTP") as smtp:
        alerts.send_email(s, "Subj", "plain", "<p>html</p>")
    conn = smtp.return_value.__enter__.return_value
    conn.starttls.assert_called_once()
    conn.login.assert_called_once_with("u@example.com", "pw")
    msg = conn.send_message.call_args[0][0]
    assert msg["To"] == "t@example.com" and msg["Subject"] == "Subj"
    assert msg.get_body(("html",)).get_content().strip() == "<p>html</p>"


def test_state_roundtrip(tmp_path):
    f = tmp_path / "state.json"
    assert alerts.load_previous(f) == set()
    alerts.save_sent(["AAA", "BBB"], f)
    assert alerts.load_previous(f) == {"AAA", "BBB"}


def test_cli_dry_run(tmp_path, monkeypatch, capsys):
    import send_alerts
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "s.json"))
    assert send_alerts.main(["--mode", "demo", "--dry-run", "--always", "--research", "10"]) == 0
    out = capsys.readouterr().out
    assert "Stock Pulse India" in out and "DEMO MODE" in out
    assert not (tmp_path / "s.json").exists()  # a dry run records nothing


def test_cli_sends_and_remembers(tmp_path, monkeypatch, capsys):
    import send_alerts
    monkeypatch.setenv("ALERT_STATE_FILE", str(tmp_path / "s.json"))
    for k, v in {"SMTP_USER": "u@example.com", "SMTP_PASSWORD": "pw", "ALERT_TO": "t@example.com"}.items():
        monkeypatch.setenv(k, v)
    with mock.patch("smtplib.SMTP") as smtp:
        assert send_alerts.main(["--mode", "demo", "--always", "--research", "10"]) == 0
    smtp.return_value.__enter__.return_value.send_message.assert_called_once()
    assert (tmp_path / "s.json").exists()
    assert "Sent to t@example.com" in capsys.readouterr().out


def test_cli_refuses_without_settings(monkeypatch):
    import send_alerts
    for k in ("SMTP_USER", "SMTP_PASSWORD", "ALERT_TO"):
        monkeypatch.delenv(k, raising=False)
    assert send_alerts.main(["--mode", "demo"]) == 2
