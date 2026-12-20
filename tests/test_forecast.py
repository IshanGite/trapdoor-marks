from datetime import date

import numpy as np
import polars as pl
import pytest

from trapdoor.forecast import implied, model, positions as P

Q = [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30)]


def test_link_names_joins_renames_but_not_coexisting_names():
    m = P.link_names({"pluralsight application software": {Q[0]}, "pluralsight": {Q[1], Q[2]},
                      "phoenix newco": {Q[0]}, "phoenix newco two": {Q[0], Q[1]}, "cop": {Q[0]}, "cop hometown": {Q[1]}})
    assert m["pluralsight application software"] == "pluralsight"
    assert m["phoenix newco two"] == "phoenix newco two"   # on the same schedule: two borrowers
    assert m["cop hometown"] == "cop hometown"             # a short one-word root is not safe


def test_root_strips_instrument_words():
    assert P.root("b2b packaging delayed draw") == "b2b packaging"
    assert P.root("medlearning term loan one march 26") == "medlearning one"
    assert P.root("troon golf l l c") == "troon golf"


def _outcome(p1, f1, present=True, filed=True):
    start = pl.DataFrame({"cik": [1], "borrower": ["a"], "ddate": [Q[0]], "px": [99.0], "fc": [100.0]})
    row = {"cik": [1], "borrower": ["a"], "ddate": [Q[1]]}
    empty = pl.DataFrame(schema={"cik": pl.Int64, "borrower": pl.String, "ddate": pl.Date, "px": pl.Float64, "fc": pl.Float64})
    later = pl.DataFrame({**row, "px": [p1], "fc": [f1]}) if p1 is not None else empty
    pres = pl.DataFrame(row) if present else empty.select("cik", "borrower", "ddate")
    fl = pl.DataFrame({"cik": [1], "ddate": [Q[1]]}) if filed else empty.select("cik", "ddate")
    return P.outcomes(start, later, pres, fl, 1).row(0, named=True)


def test_outcome_states():
    assert _outcome(90.0, 91.0)["state"] == "markdown"
    assert _outcome(98.0, 99.0)["state"] == "held"
    r = _outcome(60.0, 100.0)                                # par jumped, value against cost did not move
    assert r["state"] == "held" and r["unconfirmed"]
    assert _outcome(None, None, present=False)["state"] == "exit"
    assert _outcome(None, None, present=True)["state"] == "censored"
    assert _outcome(None, None, present=False, filed=False)["state"] == "censored"


def test_reserved_dates_are_refused():
    with pytest.raises(ValueError):
        P.build(pl.DataFrame(), pl.DataFrame(), 1, last_start=date(2026, 3, 31))


def test_logit_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(40000), rng.normal(size=40000)])
    y = (rng.random(40000) < model.sigmoid(x @ np.array([-3.0, 0.8]))).astype(float)
    assert np.allclose(model.fit_logit(x, y, ridge=0.0), [-3.0, 0.8], atol=0.06)


def test_walk_forward_trains_only_on_closed_windows(monkeypatch):
    qs = [date(2023, 3, 31), date(2023, 6, 30), date(2023, 9, 30), date(2023, 12, 31)]
    d = pl.DataFrame({"ddate": [q for q in qs for _ in range(100)], "y": [i % 2 == 0 for _ in qs for i in range(100)]})
    seen = []
    monkeypatch.setattr(model, "predict", lambda tr, te: seen.append((te["ddate"][0], tr["ddate"].max())) or {"own": np.zeros(te.height)})
    model.walk_forward(d, h=2, min_train_events=1)
    assert seen == [(qs[2], qs[0]), (qs[3], qs[1])]


def test_auc_handles_ties():
    assert model.auc(np.array([True, False, True, False]), np.ones(4)) == 0.5


def test_implied_loss_scales_discount_by_leverage():
    f = pl.DataFrame({"cik": [1, 2], "navps": [10.0, 10.0], "nav": [100.0, 100.0], "investments": [200.0, 100.0], "cost": [200.0, 100.0]})
    r = implied.implied_loss(f, pl.DataFrame({"cik": [1, 2], "ticker": ["LEV", "UNL"], "price": [8.0, 8.0]}))
    assert dict(r.select("ticker", "implied_loss").iter_rows()) == pytest.approx({"LEV": 0.10, "UNL": 0.20})


def test_common_ticker_is_the_first_listed():
    j = {"fields": ["cik", "name", "ticker", "exchange"], "data": [[7, "C", "CION", "NYSE"], [7, "C", "CICB", "NYSE"]]}
    assert implied.common_tickers(j, [7])["ticker"].to_list() == ["CION"]


def test_software_labels_do_not_look_ahead():
    from trapdoor.forecast import nowcast
    s = pl.DataFrame({"cik": [1, 2, 1], "root": ["acme", "acme", "bolt"], "ddate": [Q[0], Q[1], Q[0]],
                      "raw_ident": ["Acme Inc", "Acme Inc | Software", "Bolt LLC"]})
    got = {(r, d): (a, b) for r, d, a, b in nowcast.software_labels(s).iter_rows()}
    assert got[("acme", Q[0])] == (False, True)     # the software label only appears a quarter later
    assert got[("acme", Q[1])] == (True, False)
    assert got[("bolt", Q[0])] == (False, True)


def test_quarter_returns_compound_three_months_and_refuse_two():
    from trapdoor.forecast import nowcast as N
    m = pl.DataFrame({"month": [date(2024, 4, 30), date(2024, 5, 31), date(2024, 6, 30), date(2024, 7, 31), date(2024, 8, 31)], "ret": [0.1, 0.0, -0.1, 0.5, 0.5]})
    r = N.quarter_returns(m, [date(2024, 3, 31), date(2024, 6, 30)], "x")["x"].to_list()
    assert r[0] == pytest.approx(1.1 * 0.9 - 1) and r[1] is None


def test_nport_months_end_on_the_report_date():
    from trapdoor.forecast import nport
    xml = '<e xmlns="u"><repPdDate>2026-02-28</repPdDate><monthlyTotReturn classId="Z" rtn1="9" rtn2="9" rtn3="9"/><monthlyTotReturn classId="C" rtn1="1.0" rtn2="-2.0" rtn3="3.0"/></e>'
    assert nport.parse(xml, "C") == [(date(2025, 12, 31), 0.01), (date(2026, 1, 31), -0.02), (date(2026, 2, 28), 0.03)]


def test_frozen_forecast_is_never_rewritten(tmp_path):
    from trapdoor.forecast import freeze
    (tmp_path / "f").mkdir()
    with pytest.raises(FileExistsError):
        freeze.write(pl.DataFrame({"a": [1]}), {}, {}, tmp_path / "f", tmp_path)


def test_relval_residual_ignores_what_the_book_explains():
    from trapdoor.forecast import relval as R
    rng = np.random.default_rng(1)
    n = 30
    x = rng.uniform(0, 1, (n, 5))
    extra = np.zeros(n)
    extra[3] = -0.5                                     # one fund is cheap for no reason in its book
    d = pl.DataFrame({b: x[:, i] for i, b in enumerate(R.BOOK)}).with_columns(pl.Series("log_prem", -0.8 * np.clip(x[:, 0], *np.quantile(x[:, 0], [0.05, 0.95])) + extra), pl.lit(Q[0]).alias("ddate"))
    assert R.add_signals(d)["residual"].arg_max() == 3


def _px(rows):
    return pl.DataFrame(rows, schema=["cik", "ddate", "price"], orient="row")


NO_SPLIT = pl.DataFrame(schema={"cik": pl.Int64, "ddate": pl.Date})


def test_relval_returns_add_distributions_and_skip_reserved_dates():
    from trapdoor.forecast import relval as R
    d = pl.DataFrame({"cik": [1, 1], "ddate": [date(2025, 12, 31), date(2026, 3, 31)], "form": [date(2026, 3, 31), date(2026, 6, 30)]})
    px = _px([(1, date(2026, 3, 31), 10.0), (1, date(2026, 6, 30), 9.0), (1, date(2026, 9, 30), 5.0)])
    paid = pl.DataFrame({"cik": [1, 1], "ddate": [date(2026, 6, 30), date(2026, 9, 30)], "paid": [0.5, 0.5]})
    r = R.add_returns(d, px, paid, NO_SPLIT)
    assert r["ddate"].to_list() == [date(2025, 12, 31)] and r["ret"][0] == pytest.approx(-0.05)
    assert R.add_returns(d, px, paid, pl.DataFrame({"cik": [1], "ddate": [date(2026, 6, 30)]})).height == 0


def test_relval_panel_drops_a_filing_made_after_formation(monkeypatch):
    from trapdoor.forecast import relval as R
    monkeypatch.setattr(R, "MIN_FUNDS", 1)
    t, f = date(2024, 3, 31), date(2024, 6, 30)
    base = {"ddate": t, "usable": True, "navps": 10.0, "nav": 1e9, "assets": 2e9, "investments": 1.9e9}
    funds = pl.DataFrame([{**base, "cik": 1, "filed": date(2024, 5, 8)}, {**base, "cik": 2, "filed": date(2024, 7, 1)}])
    q = pl.DataFrame([{"cik": c, "ddate": t, "under90": 0.1, "pik_share": 0.1, "loan_mark": 0.0, "loans": 50, "loan_fv": 1e9, "loans_filed": date(2024, 5, 8)} for c in (1, 2)])
    d = R.panel(funds, q, _px([(1, t, 9.0), (1, f, 8.0), (2, f, 8.0)]), NO_SPLIT)
    assert d["cik"].to_list() == [1]
    assert d["log_prem"][0] == pytest.approx(np.log(0.8)) and d["log_prem_book"][0] == pytest.approx(np.log(0.9))


def _facts(rows):
    return pl.DataFrame([{"adsh": a, "cik": 1, "filed": f, "ddate": d, "tag": t, "qtrs": q, "v": v} for a, f, d, t, q, v in rows], schema_overrides={"qtrs": pl.Int32})


def test_sec_price_ignores_a_preferred_share_and_takes_the_first_filing():
    from trapdoor.forecast import secprice as S
    t, navs = date(2026, 9, 30), pl.DataFrame({"cik": [1], "ddate": [date(2026, 9, 30)], "navps": [5.0]})
    f = _facts([("a", date(2026, 11, 4), t, "SharePrice", 0, 25.0), ("a", date(2026, 11, 4), t, "InvestmentCompanyMarketValuePerShare", 0, 2.0),
                ("b", date(2026, 12, 4), t, "InvestmentCompanyMarketValuePerShare", 0, 3.0)])
    assert S.prices(f, navs)["price"].to_list() == [2.0]


def test_distributions_come_from_year_to_date_differences_and_are_never_zero_filled():
    from trapdoor.forecast import secprice as S
    tag, d = "InvestmentCompanyDistributionToShareholdersPerShare", [date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31)]
    f = _facts([("a", date(2025, 5, 1), d[0], tag, 1, 0.4), ("b", date(2025, 8, 1), d[1], tag, 2, 0.9), ("d", date(2026, 2, 1), d[3], tag, 4, 1.8)])
    got = dict(S.distributions(f, _px([(1, x, 10.0) for x in d])).select("ddate", "paid").iter_rows())
    assert got == {d[0]: pytest.approx(0.4), d[1]: pytest.approx(0.5)}   # Q3 is missing, so neither Q3 nor Q4 can be built


def test_split_is_found_only_when_price_and_nav_jump_together():
    from trapdoor.forecast import secprice as S
    a, b = date(2024, 3, 31), date(2024, 6, 30)
    navs = pl.DataFrame({"cik": [1, 1, 2, 2], "ddate": [a, b, a, b], "navps": [10.0, 20.0, 10.0, 10.0]})
    px = pl.DataFrame({"cik": [1, 1, 2, 2], "ddate": [a, b, a, b], "price": [9.0, 18.0, 9.0, 4.0]})
    assert S.splits(px, navs)["cik"].to_list() == [1]


def test_long_short_charges_costs():
    from trapdoor.forecast import relval as R
    d = pl.DataFrame({"ddate": [Q[0]] * 3, "cik": [1, 2, 3], "s": [0.0, 1.0, 2.0], "ret": [0.0, 0.0, 0.0]})
    assert R.long_short(d, "s")[0] == pytest.approx(-(2 * R.COST + R.BORROW / 4))


def test_navlead_partial_ic_finds_signal_beyond_controls():
    from trapdoor.forecast import navlead as N
    rng = np.random.default_rng(3)
    c, s = rng.normal(size=400), rng.normal(size=400)
    g = pl.DataFrame({"c": c, "discount": c + s, "only_c": c + rng.normal(size=400) * 0.1, "both": c - s})
    assert abs(N.partial_ic(g, "only_c", ["c"])) < 0.15
    assert N.partial_ic(g, "both", ["c"]) < -0.8


def test_frozen_signal_uses_price_and_nav_at_the_book_date():
    from trapdoor.forecast import navlead as N
    a = date(2026, 9, 30)
    f = pl.DataFrame([{"cik": 1, "ddate": N._q(a, -k), "navps": v, "nav": 1e9, "usable": True} for k, v in enumerate((9.0, 10.0, 10.0, 12.0))])
    r = N.signals(f, _px([(1, a, 8.1), (1, N._q(a, -1), 99.0)]), pl.DataFrame({"cik": [1], "ticker": ["A"]}), a).to_dicts()[0]
    assert (r["log_prem"], r["nav_prev"], r["nav_prev3"]) == pytest.approx((np.log(0.9), np.log(0.9), np.log(0.75)))


def test_fund_ranks_put_the_deepest_discount_first():
    from trapdoor.forecast import freeze
    d = pl.DataFrame({"cik": [1, 2, 3], "ticker": list("ABC"), "log_prem": [0.1, -0.5, None], "nav_prev": [0.0, -0.1, 0.0], "nav_prev3": [0.0, 0.1, 0.0]})
    assert freeze.fund_ranks(d).to_dicts() == [{"cik": 1, "ticker": "A", "rank_discount": 2, "rank_nav_1q": 2, "rank_nav_3q": 1}, {"cik": 2, "ticker": "B", "rank_discount": 1, "rank_nav_1q": 1, "rank_nav_3q": 2}]


def test_score_detects_a_changed_file(tmp_path):
    import json
    from trapdoor.forecast import score
    (tmp_path / "forecast.csv").write_text("a\n1\n")
    (tmp_path / "meta.json").write_text(json.dumps({"forecast_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="changed after"):
        score.load(tmp_path)


def test_fund_score_finds_planted_signal_and_not_noise():
    from trapdoor.forecast import score
    rng = np.random.default_rng(5)
    s = [rng.normal(size=40) for _ in range(4)]
    mk = lambda w: pl.concat([pl.DataFrame({"quarter": [q] * 40, "rank_discount": x.argsort().argsort() + 1, "rank_nav_1q": rng.permutation(40), "rank_nav_3q": rng.permutation(40),
                                            "nav_change": w * x + rng.normal(size=40)}) for q, x in enumerate(s)])
    a, b = score.funds(mk(1.0), 2000), score.funds(mk(0.0), 2000)
    assert a["partial_ic"] < -0.5 and a["p_one_sided"] < 0.01 and b["p_one_sided"] > 0.05


def _sched(rows):
    d = [{"cik": c, "root": r, "ddate": Q[0], "adsh": f"a{c}", "name": "n", "raw_ident": i, "ident": i, "principal": p, "cost": k, "fair_value": v, "spread": s, "rate": None, "pik_rate": None,
          "facility_class": "first_lien", "gated": True, "filed": Q[0]} for c, r, i, p, k, v, s in rows]
    return pl.DataFrame(d, schema_overrides={"rate": pl.Float64, "pik_rate": pl.Float64, "spread": pl.Float64})


def test_explorer_drops_rows_that_differ_for_other_reasons(monkeypatch):
    from trapdoor.forecast import explorer as X
    monkeypatch.setattr(X, "MIN_MANAGERS", 1), monkeypatch.setattr(X, "MIN_QUARTERS", 1)
    s = _sched([(1, "acme co", "Acme Co First Lien", 1e7, 1e7, 9.9e6, 0.06), (2, "acme co", "Acme Co First Lien", 1e7, 1e7, 8.6e6, 0.06),
                (2, "acme co", "Acme Co Delayed Draw", 5e6, 0.0, -1e5, 0.06), (3, "acme co", "Acme Co Second Lien", 1e7, 1e7, 6e6, 0.09), (4, "acme co", "Acme Co AUD", 1e7, 6.5e6, 6.5e6, 0.06),
                (5, "split co", "Split Co 1", 1e7, 1e7, 9e6, 0.05), (5, "split co", "Split Co 2", 1e7, 1e7, 5e6, 0.05), (6, "split co", "Split Co", 1e7, 1e7, 9e6, 0.05)])
    f, note = X.table(s, {i: f"m{i}" for i in range(1, 7)})
    assert dict(f.select("firm", "px").iter_rows()) == pytest.approx({"m1": 99.0, "m2": 86.0})
    assert note["layered_quarters_hidden"] == 1


def test_display_name_prefers_the_filings_own_casing():
    from trapdoor.forecast import explorer as X
    assert X.display_name("petvet care centers", ["PETVET CARE CENTERS, LLC", "PetVet Care Centers, LLC 1"]) == "PetVet Care Centers"


@pytest.mark.parametrize("ident,key", [
    ("Debt Investments IT Services Crewline Buyer, Inc. (New Relic) First Lien Term Loan Ref SOFR(Q) Spread 6.75% Maturity 11/8/2030", "it services crewline new relic"),
    ("Debt Investments, Application Software, Alchemer LLC, Senior Secured, May 2028, 1-month SOFR + 8.14%", "application software alchemer"),
    ("Investment Debt Investments  135.07% United States  128.70% 1st Lien/Senior Secured Debt  122.20% Air Comm Corporation, LLC Industry Aerospace", "air comm"),
    ("Investments in Non-Controlled, Non-Affiliated Portfolio Companies First Lien Secured Debt Issuer Name AFC-Dell Holding Corp. - Funded Revolver", "afc dell"),
    ("Investments in Non-Controlled, Non-Affiliated Portfolio Companies First Lien Secured Debt", None),
])
def test_name_is_read_out_of_a_whole_schedule_row(ident, key):
    assert P._root_of(ident) == key
    assert P._shared_root_of(ident) is None                   # never used to compare across funds


def test_a_heading_shared_by_many_rows_is_not_a_borrower():
    day = date(2025, 12, 31)
    def rows(industry, n):
        return [{"cik": 1, "adsh": "a", "ddate": day, "period": day, "filed": day, "is_loan_row": True, "spread": 0.05,
                 "ident": f"Debt Investments {industry} Acme First Lien Term Loan {i}"} for i in range(n)]
    panel = pl.DataFrame(rows("Software", P.HEADING_ROWS) + rows("Insurance", P.HEADING_ROWS + 1))
    s = P.schedules(panel, pl.DataFrame({"adsh": ["a"], "ddate": [day], "status": ["ok"]}), day)
    assert s["root"].unique().to_list() == ["software acme"] and s.height == P.HEADING_ROWS


def test_gap_weights_both_loan_books_and_reports_the_breakeven():
    from trapdoor.forecast import gap
    loans = pl.DataFrame({"cik": [1, 1, 1], "fv": [60.0, 20.0, 20.0], "px": [99.0, 97.0, 70.0], "p": [0.10, 0.02, None]})
    implied = pl.DataFrame({"cik": [1, 2], "investments": [200.0, 100.0], "implied_loss": [0.16, 0.05]})
    r = gap.fund_table(loans, implied, sev=0.2, low_loss=0.1).row(0, named=True)
    assert r["markdown_p"] == pytest.approx(0.08) and r["low_share"] == pytest.approx(0.2) and r["coverage"] == pytest.approx(0.5)
    assert r["forecast_loss"] == pytest.approx(0.8 * 0.08 * 0.2 + 0.2 * 0.1) and r["breakeven_share"] == pytest.approx(0.8)


def test_gap_losses_use_the_worst_mark_for_events_and_the_last_mark_below_95():
    from trapdoor.forecast import gap
    d0, d1, d2 = date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30)
    start = pl.DataFrame({"cik": [1, 1], "borrower": ["a", "gone"], "ddate": [d0, d0], "fc": [80.0, 90.0], "fv": [1.0, 1.0]})
    values = pl.DataFrame({"cik": [1, 1], "borrower": ["a", "a"], "ddate": [d1, d2], "fc": [40.0, 60.0]})
    assert gap.severity(start.head(1), values) == pytest.approx(0.40)
    assert gap.further_loss(start, values) == pytest.approx((0.25 + 0.0) / 2)


# -- F1: freeze, score, decide -------------------------------------------------------------------------
def _scored_book(dest, asof, rng, skill, n=400):
    """A book already scored: the challenger is right to the degree `skill`, and own price knows only the average."""
    import hashlib, json
    y = rng.random(n) < 0.1
    p = np.clip(0.1 + skill * (y - 0.1), 0.01, 0.99)
    pl.DataFrame({"cik": range(n), "borrower": [f"b{asof}{i}" for i in range(n)], "ddate": [asof] * n, "state": ["markdown" if v else "held" for v in y],
                  "p_baserate_1q": [0.1] * n, "p_markdown_1q": [0.1] * n, "p_challenger_1q": p}).write_csv(dest / "scored_loans.csv")
    m = 30
    disc = rng.permutation(m) + 1
    pl.DataFrame({"cik": range(m), "ticker": [f"T{i}" for i in range(m)], "rank_discount": disc, "rank_nav_1q": rng.permutation(m) + 1, "rank_nav_3q": rng.permutation(m) + 1,
                  "nav_change": disc / 1000 + rng.normal(0, 0.005, m), "quarter": [str(asof)] * m}).write_csv(dest / "scored_funds.csv")
    sha = {f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in ("scored_loans.csv", "scored_funds.csv")}
    (dest / "score.json").write_text(json.dumps({"asof": str(asof), "rows_sha256": sha}))


def _books(tmp_path, skills, dates=None):
    from trapdoor.forecast import score
    rng, out = np.random.default_rng(1), []
    for asof, skill in zip(dates or score.BOOKS, skills):
        dest = tmp_path / str(asof)
        dest.mkdir()
        _scored_book(dest, asof, rng, skill)
        out.append(dest)
    return out


def test_decide_adopts_a_challenger_that_wins_every_book(tmp_path):
    from trapdoor.forecast import score
    r = score.decide(_books(tmp_path, [0.3] * 4))
    assert r["adopt_challenger"] and r["books_won"] == 4 and r["missed"] == [] and r["fund_signal_supported"]


def test_decide_rejects_a_gain_that_comes_from_one_book(tmp_path):
    from trapdoor.forecast import score
    r = score.decide(_books(tmp_path, [0.9, -0.02, -0.02, 0.9]))
    assert r["loans"]["models"]["p_challenger_1q"]["gain_over_own_price"]["ci95_borrower"][0] > 0
    assert r["books_won"] == 2 and not r["adopt_challenger"]


def test_decide_makes_no_decision_on_two_books_and_lists_the_missed(tmp_path):
    from trapdoor.forecast import score
    r = score.decide(_books(tmp_path, [0.3, 0.3]))
    assert r["decision"].startswith("none") and r["missed"] == ["2027-03-31", "2027-06-30"] and "adopt_challenger" not in r


def test_decide_refuses_changed_rows_and_books_that_are_not_f1s(tmp_path):
    from trapdoor.forecast import score
    dests = _books(tmp_path, [0.3] * 3)
    f = dests[1] / "scored_loans.csv"
    f.write_text(f.read_text().replace("held", "markdown", 1))
    with pytest.raises(ValueError, match="changed after it was scored"):
        score.decide(dests)
    other = tmp_path / "x"
    other.mkdir()
    with pytest.raises(ValueError, match="not F1's books"):
        score.decide(_books(other, [0.3] * 3, [date(2025, 9, 30), date(2026, 9, 30), date(2026, 12, 31)]))


def test_score_run_is_once_only_and_refuses_a_late_publication(tmp_path, monkeypatch):
    import hashlib, json
    from trapdoor.forecast import score
    (tmp_path / "forecast.csv").write_text("cik,asof\n1,2026-09-30\n")
    sha = hashlib.sha256((tmp_path / "forecast.csv").read_bytes()).hexdigest()
    (tmp_path / "meta.json").write_text(json.dumps({"asof": "2026-09-30", "forecast_sha256": sha}))
    scored = pl.DataFrame({"cik": [1], "borrower": ["b"], "ddate": [date(2026, 9, 30)], "state": ["held"], "p_markdown_1q": [0.1], "p_markdown_4q": [0.2]})
    monkeypatch.setattr(score, "outcomes", lambda *a: scored)
    monkeypatch.setattr(score, "loans", lambda d, h: {"n": d.height})
    with pytest.raises(ValueError, match="too late"):
        score.run(tmp_path, date(2027, 2, 1), None, None, None)
    score.run(tmp_path, date(2027, 1, 31), None, None, None)
    assert "p_markdown_4q" not in (tmp_path / "scored_loans.csv").read_text()
    with pytest.raises(FileExistsError):
        score.run(tmp_path, date(2027, 1, 31), None, None, None)
    score.run(tmp_path, date(2027, 1, 31), None, None, None, h=4)
    assert (tmp_path / "score_4q.json").exists()


def test_funds_that_filed_before_publication_are_dropped():
    from trapdoor.forecast import score
    a, b = date(2026, 9, 30), date(2026, 12, 31)
    hist = pl.DataFrame({"cik": [1, 1, 2, 2], "ddate": [a, b, a, b], "filed": [date(2026, 11, 5), date(2027, 1, 20), date(2026, 11, 5), date(2027, 2, 20)],
                         "navps": [10.0, 9.0, 10.0, 9.5], "shares": [1e6] * 4})
    ranks = pl.DataFrame({"cik": [1, 2], "ticker": ["A", "B"], "rank_discount": [1, 2], "rank_nav_1q": [1, 2], "rank_nav_3q": [1, 2]})
    d = score.fund_outcomes(ranks, hist, a, date(2027, 1, 25))
    assert d["cik"].to_list() == [2] and d["nav_change"][0] == pytest.approx(np.log(0.95))


def test_freeze_refuses_a_fund_list_from_another_date():
    from trapdoor.forecast import freeze
    for listed in (pl.DataFrame({"cik": [1], "ticker": ["A"]}), pl.DataFrame({"cik": [1], "ticker": ["A"], "asof": [date(2026, 6, 30)]})):
        with pytest.raises(ValueError, match="another date"):
            freeze.run(None, None, [], listed, date(2026, 9, 30))


def test_f1_rules_match_the_code():
    from pathlib import Path
    from trapdoor._shared import prereg
    from trapdoor.forecast import score
    root = Path(__file__).resolve().parents[1]
    s = prereg.load_spec("F1", root / "specs")
    p = s["parameters"]
    assert tuple(s["freezes"]["books"]) == score.BOOKS
    assert (p["publish_within_days"], p["min_books"], p["books_the_challenger_must_win"], p["alpha"]) == (score.PUBLISH_DAYS, score.MIN_BOOKS, score.MIN_BOOKS, score.ALPHA)
    assert p["at_risk_price"] == P.AT_RISK
    import inspect
    assert inspect.signature(score.funds).parameters["draws"].default == p["permutation_draws"]
    assert inspect.signature(score.loans).parameters["draws"].default == p["bootstrap_draws"]
    prereg.spec_digest(s)   # every listed module can be found


def test_f1_locks_every_module_its_code_imports():
    import ast
    import importlib.util as iu
    from pathlib import Path
    from trapdoor._shared import prereg
    listed = set(prereg.load_spec("F1", Path(__file__).resolve().parents[1] / "specs")["code"]["modules"])

    def is_file(name: str) -> bool:
        try:
            found = iu.find_spec(name)
        except ModuleNotFoundError:   # a function or constant, not a module
            return False
        return found is not None and found.submodule_search_locations is None

    for module in listed:
        for node in ast.walk(ast.parse(Path(iu.find_spec(module).origin).read_text())):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = iu.resolve_name("." * node.level + (node.module or ""), module.rsplit(".", 1)[0])
                used = {n for n in (base, *(f"{base}.{a.name}" for a in node.names)) if is_file(n)}
                used -= {"trapdoor._shared.sec"}   # only downloads; the files it fetches are pinned by hash
                assert used <= listed, f"{module} imports {used - listed}"


def test_a_spec_with_dates_registers_and_verifies(tmp_path):
    from pathlib import Path
    from trapdoor._shared import prereg
    specs, reg = Path(__file__).resolve().parents[1] / "specs", prereg.Registry(tmp_path / "r.jsonl")
    reg.register("F1", spec_dir=specs)
    assert len(reg.verify()) == 1
    prereg.require_registered("F1", reg, specs)
