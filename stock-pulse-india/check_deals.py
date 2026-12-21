"""Shows what NSE's bulk/block deal sources return, and how the scan reads them.

Usage: python check_deals.py [--days 7]
"""
import argparse
import io

import pandas as pd
import requests

from stockpulse import research


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()
    nse = research.NSESession()
    frm = (pd.Timestamp.now() - pd.Timedelta(days=a.days)).strftime("%d-%m-%Y")
    to = pd.Timestamp.now().strftime("%d-%m-%Y")
    for path in ("historical/bulk-deals", "historical/block-deals", "snapshot-capital-market-largedeal"):
        try:
            j = nse.get(path, **({"from": frm, "to": to} if "historical" in path else {}))
            if isinstance(j, dict):
                print(f"{path}: dict keys {list(j)}")
                for k, v in j.items():
                    if isinstance(v, list):
                        print(f"  {k}: {len(v)} rows; first: {v[:1]}")
            else:
                print(f"{path}: list of {len(j)}; first: {j[:1]}")
        except Exception as e:  # noqa: BLE001
            print(f"{path}: FAILED {e!r}")
    for kind in ("bulk", "block"):
        url = f"https://nsearchives.nseindia.com/content/equities/{kind}.csv"
        try:
            r = requests.get(url, headers=research.UA, timeout=15)
            print(f"{url}: HTTP {r.status_code}, {len(r.content)} bytes")
            if r.status_code == 200:
                df = pd.read_csv(io.BytesIO(r.content))
                print(df.head(3).to_string())
        except Exception as e:  # noqa: BLE001
            print(f"{url}: FAILED {e!r}")
    t = research.fetch_deals_table(nse, a.days)
    print("\nScan's deal table:", None if t is None else f"{len(t)} rows")
    if t is not None:
        print(t.head(20).to_string())


if __name__ == "__main__":
    main()
