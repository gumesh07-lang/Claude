"""Run the full live scan and save it for the dashboard to load (used by GitHub Actions).

  python publish_scan.py --out scan-out            # NSE and BSE, default settings
  python publish_scan.py --exchange NSE --out out
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stockpulse import snapshot  # noqa: E402
from stockpulse.pipeline import run_scan  # noqa: E402
from stockpulse.research import SOURCES  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exchange", choices=["NSE", "BSE"], action="append")
    ap.add_argument("--mode", choices=["live", "demo"], default="live")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    failures = 0
    for ex in a.exchange or ["NSE", "BSE"]:
        t0 = time.time()
        try:
            scan = run_scan(a.mode, ex, snapshot.DEFAULT_TOP_K, snapshot.DEFAULT_HORIZON)
        except Exception as e:  # noqa: BLE001
            print(f"{ex}: scan failed: {e}", file=sys.stderr)
            failures += 1
            continue
        path = snapshot.save(scan, a.out, ex)
        n = len(scan.research)
        works = {s: sum(r[s].confidence > 0 for r in scan.research.values() if s in r) for s in SOURCES[1:]}
        print(f"{ex}: {len(scan.scores)} stocks, {n} researched, {time.time() - t0:.0f}s, "
              f"{path.stat().st_size / 1e6:.1f} MB -> {path.name}")
        print("   sources with data: " + ", ".join(f"{s} {k}/{n}" for s, k in works.items()))
    return 1 if failures == len(a.exchange or ["NSE", "BSE"]) else 0


if __name__ == "__main__":
    sys.exit(main())
