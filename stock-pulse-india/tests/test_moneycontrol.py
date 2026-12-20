import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockpulse import moneycontrol, research  # noqa: E402

HITS = [
    {"sc_id": "SMM01", "pdt_dis_nm": "Shri M M Softek&nbsp;<span>INE981A01013, 532258</span>",
     "forum_topics_url": "https://mmb.moneycontrol.com/forum-topics/stocks/shri-m-m-soft-71830.html"},
    {"sc_id": "MM", "pdt_dis_nm": "Mahindra and Mahindra&nbsp;<span>INE101A01026, M&M, 500520</span>",
     "forum_topics_url": "https://mmb.moneycontrol.com/forum-topics/stocks/mm-4662.html"},
]


def test_pick_topic_matches_symbol_exactly():
    assert moneycontrol.pick_topic("M&M", HITS) == ("MM", "4662")
    assert moneycontrol.pick_topic("MMSOFT", HITS) is None


def test_spam_filter():
    assert moneycontrol.is_spam("Join Neha on Telegram for levels")
    assert moneycontrol.is_spam("Delivery calls PINGG ON WHTSZAP Eight 44553")
    assert moneycontrol.is_spam("Free tips, 95% accuracy, contact now")
    assert not moneycontrol.is_spam("TCS selected by MHADA as technology partner, good for margins")


class FakeResp:
    def __init__(self, payload):
        self.payload, self.ok = payload, True

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, pages):
        self.pages, self.calls = pages, 0

    def get(self, url, params=None, **_):
        page = self.pages[min(self.calls, len(self.pages) - 1)]
        self.calls += 1
        return FakeResp(page)


def _msg(days_ago, text):
    when = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")
    return {"ent_date": when, "message": text}


def test_fetch_posts_keeps_recent_non_spam_and_stops_at_old_posts():
    page1 = {"success": 1, "data": {"topicDetails": {"Followers": 10},
             "list": [_msg(0, "Results beat estimates, strong growth"), _msg(1, "Join my Telegram channel"),
                      _msg(2, "<b>Weak</b> guidance, margins under pressure")] + [_msg(3, "ok")] * 26
             + [_msg(9, "old post")]}}
    sess = FakeSession([page1])
    posts, spam, topic = moneycontrol.fetch_posts("4662", sess)
    assert spam == 1 and "Weak guidance, margins under pressure" in posts
    assert "old post" not in posts and topic["Followers"] == 10
    assert sess.calls == 1  # an old post on page 1 means no need for page 2


def test_forum_claims_are_not_warning_signs():
    r = research.score_forums(["This is a fraud company, SEBI probe coming"] * 5)
    assert r.red_flags == []


def test_more_spam_and_forum_slang():
    assert moneycontrol.is_spam("SRINIVASA HYD, Professional Trading Updates in Stock Futures and Options with Clear Entry and Exit Levels")
    bear = ["Suzlon has a very deep down target, shorts and sell on rise strategy is applied",
            "Monday lower circuit, book profit and exit", "HCLTech and MNM only dabba movement"]
    bull = ["Upper circuit tomorrow, breakout confirmed, accumulate on dips",
            "Strong results, will touch new high soon"]
    assert research.forum_sentiment(bear) < -0.5
    assert research.forum_sentiment(bull) > 0.5
    assert research.forum_sentiment(["What will the target before expiry"]) == 0
