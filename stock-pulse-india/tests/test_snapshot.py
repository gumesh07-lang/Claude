import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockpulse import snapshot  # noqa: E402
from stockpulse.combine import combine_all  # noqa: E402
from stockpulse.pipeline import run_scan  # noqa: E402


def test_roundtrip_is_small_and_usable(tmp_path):
    scan = run_scan("demo", top_k=10)
    path = snapshot.save(scan, tmp_path, "NSE", 20, 10)
    assert path.name == "scan-NSE-h20-k10.pkl.gz"
    assert path.stat().st_size < 3_000_000
    saved_at, back = snapshot.loads(path.read_bytes())
    assert (datetime.now(timezone.utc) - saved_at).total_seconds() < 60
    assert all(len(df) <= snapshot.KEEP_PRICE_DAYS for df in back.prices.values())
    table = combine_all(back.scores, back.avg_prob, back.research)
    assert table["researched"].sum() >= 10 and len(back.report.yearly) >= 2


class Resp:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content


def test_fetch_rejects_missing_stale_or_broken(tmp_path):
    scan = run_scan("demo", top_k=10)
    blob = snapshot.dumps(scan)
    with mock.patch("requests.get", return_value=Resp(200, blob)):
        assert snapshot.fetch("NSE") is not None
    with mock.patch("requests.get", return_value=Resp(404)):
        assert snapshot.fetch("NSE") is None
    with mock.patch("requests.get", return_value=Resp(200, b"not a scan")):
        assert snapshot.fetch("NSE") is None
    old = datetime.now(timezone.utc) + timedelta(hours=100)
    with mock.patch("requests.get", return_value=Resp(200, blob)), \
         mock.patch.object(snapshot, "datetime", wraps=datetime) as dt:
        dt.now.return_value = old
        assert snapshot.fetch("NSE") is None
