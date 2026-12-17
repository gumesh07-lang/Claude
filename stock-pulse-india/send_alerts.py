"""Run a scan and email the top picks. Made for scheduling (cron, Task Scheduler, GitHub Actions).

Examples:
  python send_alerts.py                     # live NSE scan, email if any stock qualifies
  python send_alerts.py --dry-run           # print the email instead of sending it
  python send_alerts.py --mode demo --always --dry-run
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stockpulse.alerts import (AlertCriteria, EmailSettings, build_email, load_previous,  # noqa: E402
                               save_sent, select_picks, send_email)
from stockpulse.combine import combine_all  # noqa: E402
from stockpulse.pipeline import run_scan  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["live", "demo"], default="live")
    ap.add_argument("--exchange", choices=["NSE", "BSE"], default="NSE")
    ap.add_argument("--horizon", type=int, default=20, help="look-ahead in trading days")
    ap.add_argument("--research", type=int, default=30, help="stocks to research in depth")
    ap.add_argument("--min-prob", type=float, help="override ALERT_MIN_PROB")
    ap.add_argument("--min-agree", type=int, help="override ALERT_MIN_AGREE")
    ap.add_argument("--max-picks", type=int, help="override ALERT_MAX_PICKS")
    ap.add_argument("--always", action="store_true", help="send even when no stock qualifies")
    ap.add_argument("--only-new", action="store_true", help="send only if a pick is new since the last alert")
    ap.add_argument("--dry-run", action="store_true", help="print instead of sending")
    ap.add_argument("-v", "--verbose", action="store_true", help="show progress for every stock")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    criteria = AlertCriteria.from_env()
    for attr, val in [("min_prob", a.min_prob), ("min_agree", a.min_agree), ("max_picks", a.max_picks)]:
        if val is not None:
            setattr(criteria, attr, val)

    settings = None
    if not a.dry_run:
        try:
            settings = EmailSettings.from_env()
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2

    scan = run_scan(a.mode, a.exchange, a.research, a.horizon)
    table = combine_all(scan.scores, scan.report.base_rate, scan.research)
    picks = select_picks(table, criteria)
    previous = load_previous()
    new = set(picks["symbol"]) - previous
    print(f"{len(picks)} stock(s) qualify, {len(new)} new: {', '.join(picks['symbol']) or 'none'}")

    if picks.empty and not a.always:
        print("Nothing to send (use --always to send anyway).")
        return 0
    if a.only_new and not new:
        print("No new picks since the last alert; not sending.")
        return 0

    subject, text, html_body = build_email(picks, scan.report.base_rate, scan.as_of, a.exchange,
                                           a.horizon, a.mode, criteria, previous)
    if a.dry_run:
        print("\n" + text)
        return 0
    send_email(settings, subject, text, html_body)
    save_sent(list(picks["symbol"]))
    print(f"Sent to {', '.join(settings.to)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
