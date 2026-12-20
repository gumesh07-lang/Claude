import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stockpulse import screener  # noqa: E402


def _table(section, header, rows):
    th = "".join(f"<th>{h}</th>" for h in [""] + header)
    trs = "".join("<tr><td class='text'>" + label + "&nbsp;<span>+</span></td>"
                  + "".join(f"<td>{v}</td>" for v in vals) + "</tr>" for label, vals in rows)
    return (f'<section id="{section}" class="card"><div><table class="data-table">'
            f"<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div></section>")


Q = ["Sep 2025", "Dec 2025", "Mar 2026", "Jun 2026", "Sep 2026"]
Y = ["Mar 2025", "Mar 2026", "TTM"]


def _page(promoters_then="56.0%", promoters_now="56.5%", net_profit=("1,000", "1,600"),
          borrowings="500", reserves="4,500", interest="100"):
    ratios = "".join(f'<li><span class="name">{n}</span><span class="nowrap value">'
                     f'<span class="number">{v}</span></span></li>'
                     for n, v in [("Market Cap", "50,000"), ("Current Price", "1,234"),
                                  ("Stock P/E", "18.5"), ("ROCE", "22.0"), ("ROE", "19.5")])
    html = f'<ul id="top-ratios">{ratios}</ul>'
    html += _table("quarters", Q, [("Sales", ["10,000", "10,500", "11,000", "11,500", "12,500"]),
                                   ("OPM %", ["20%", "21%", "22%", "22%", "24%"]),
                                   ("Net Profit", [net_profit[0], "1,100", "1,200", "1,300", net_profit[1]])])
    html += _table("profit-loss", Y, [("Operating Profit", ["9,000", "10,000", "11,000"]),
                                      ("Interest", ["150", "120", interest])])
    html += _table("balance-sheet", Y[:2], [("Equity Capital", ["500", "500"]),
                                            ("Reserves", ["4,000", reserves]),
                                            ("Borrowings", ["700", borrowings])])
    html += _table("cash-flow", Y[:2], [("Free Cash Flow", ["1,500", "2,000"])])
    html += _table("shareholding", Q, [("Promoters", [promoters_then, "56.2%", "56.3%", "56.4%", promoters_now]),
                                       ("FIIs", ["10.0%", "10.5%", "11.0%", "11.5%", "12.0%"]),
                                       ("DIIs", ["12.0%", "12.0%", "12.5%", "12.5%", "13.0%"])])
    return screener.parse_page(html)


def test_number_parsing():
    assert screener.to_number("1,23,456") == 123456
    assert screener.to_number("+47%") == 47
    assert screener.to_number("-1,181") == -1181
    assert np.isnan(screener.to_number(""))


def test_parse_page_tables():
    page = _page()
    assert page["ratios"]["ROE"] == 19.5 and page["ratios"]["Market Cap"] == 50000
    q = page["quarters"]
    assert list(q.columns) == Q and q.loc["Sales", "Sep 2026"] == 12500
    assert page["shareholding"].loc["Promoters", "Sep 2025"] == 56.0


def test_good_company_scores_bullish():
    r = screener.score_fundamentals(_page())
    assert r.score > 0.2 and r.confidence > 0.8 and not r.red_flags
    assert r.details["Quarterly sales vs a year ago"] == "+25%"
    assert r.details["Quarterly profit vs a year ago"] == "+60%"
    assert r.details["Promoter holding, 1-year change"] == "+0.5 pts"
    assert r.details["Institutions (FII + DII), 1-year change"] == "+3.0 pts"


def test_promoter_selling_is_a_warning():
    r = screener.score_fundamentals(_page(promoters_then="60.0%", promoters_now="54.0%"))
    assert any("Promoters cut their stake by 6.0" in f for f in r.red_flags)


def test_losses_and_debt_flags():
    r = screener.score_fundamentals(_page(net_profit=("1,000", "-200")))
    assert r.details["Quarterly profit vs a year ago"] == "-120%"
    heavy = screener.score_debt(_page(borrowings="15,000", reserves="2,000", interest="9,000"))
    assert heavy.score < 0
    assert any("High debt" in f for f in heavy.red_flags)
    assert any("Weak interest coverage" in f for f in heavy.red_flags)
    light = screener.score_debt(_page())
    assert light.score > 0.5 and light.details["Debt to equity"] == "0.10"
    assert screener.score_debt(_page(), "Banks").confidence == 0


def test_missing_sections_are_harmless():
    empty = screener.parse_page("<html>nothing here</html>")
    assert screener.score_fundamentals(empty).confidence == 0
    assert screener.score_debt(empty).confidence == 0


def test_roce_skipped_for_banks():
    assert "Return on capital employed" in screener.score_fundamentals(_page()).details
    assert "Return on capital employed" not in screener.score_fundamentals(_page(), "Banks").details
