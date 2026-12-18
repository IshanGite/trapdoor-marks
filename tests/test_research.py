from datetime import date

import polars as pl

from trapdoor.marks import advisers, research


def test_adviser_extraction_patterns():
    cases = {
        'We are externally managed by Oaktree Fund Advisors, LLC, which we also refer to as "Oaktree"': "Oaktree Fund Advisors",  # lazy match stops at a suffix word; firm mapping is unaffected
        'the terms "Adviser" or "Investment Adviser" refer to MS Capital Partners Adviser Inc., our investment adviser': "MS Capital Partners Adviser Inc.",
        "performance of Goldman Sachs Asset Management, L.P. (the “Investment Adviser”); • the use": "Goldman Sachs Asset Management, L.P.",
        "We are managed by FS/EIG Advisor, LLC, or FS/EIG Advisor, a registered investment adviser": "FS/EIG Advisor, LLC",
    }
    for text, want in cases.items():
        assert advisers.extract(text)[0] == want, text


def test_firm_rules_use_adviser_not_fund_name():
    assert advisers.firm_of("Goldman Sachs Asset Management, L.P.") == "Goldman Sachs"
    assert advisers.firm_of("FS/EIG Advisor, LLC") == "FS/EIG"        # not KKR, despite the FS prefix
    assert advisers.firm_of("FS/KKR Advisor, LLC") == "KKR"
    assert advisers.firm_of("Antares Capital Credit Advisers LLC") == "Antares"   # 'Ares' must not match inside 'Antares'
    assert advisers.firm_of("SLR Capital Partners, LLC") == "SLR"


def test_auc_and_leave_one_out():
    assert research.auc(pl.Series([1.0, 2.0, 3.0, 4.0]), pl.Series([False, False, True, True])) == 1.0
    assert research.auc(pl.Series([1.0, 1.0]), pl.Series([False, True])) == 0.5
    p = pl.DataFrame({"ddate": [date(2025, 3, 31)] * 3, "key": ["x"] * 3, "manager": ["a", "b", "c"], "price": [90.0, 96.0, 99.0]})
    d = research.with_peers(p).sort("manager")
    assert d["peer"].to_list() == [97.5, 94.5, 93.0]
    assert d["dev"].to_list() == [-7.5, 1.5, 6.0]


def test_high_marker_follows_tracks_own_price():
    q = [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31), date(2025, 3, 31)]
    rows = []
    # borrower w: wide disagreement at t0, high marker later falls 8 pts; borrower t: tight, no fall
    for i, d in enumerate(q):
        rows += [dict(ddate=d, key="w", manager="hi", price=100.0 if i == 0 else 92.0, par=1.0),
                 dict(ddate=d, key="w", manager="lo", price=90.0, par=1.0),
                 dict(ddate=d, key="t", manager="hi", price=100.0, par=1.0),
                 dict(ddate=d, key="t", manager="lo", price=99.8, par=1.0)]
    ev = research.high_marker_follows(pl.DataFrame(rows), drop=5, horizon_q=4)
    first = ev.filter(pl.col("ddate") == q[0]).sort("key")
    assert first["key"].to_list() == ["t", "w"]
    assert first["event"].to_list() == [False, True]
    assert first.filter(pl.col("key") == "w")["manager"].item() == "hi"
