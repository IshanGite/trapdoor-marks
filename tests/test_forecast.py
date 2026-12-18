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


def test_quarter_returns_use_last_close_before_quarter_end():
    from trapdoor.forecast import nowcast
    p = pl.DataFrame({"date": [date(2024, 3, 28), date(2024, 6, 28), date(2024, 7, 1)], "adjClose": [100.0, 90.0, 50.0]})
    assert nowcast.quarter_returns(p, [Q[0]], "r")["r"][0] == pytest.approx(-0.10)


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


def test_relval_never_computes_reserved_returns():
    from trapdoor.forecast import relval as R
    d = pl.DataFrame({"ddate": [date(2026, 3, 31)], "ticker": ["X"], "form": [date(2026, 6, 15)]})
    assert R.add_returns(d, {"X": pl.DataFrame({"date": [date(2026, 6, 15)], "adjClose": [1.0]})}).height == 0


def test_formation_waits_75_days():
    from trapdoor.forecast import relval as R
    assert R.formation(date(2024, 3, 31), [date(2024, 6, 13), date(2024, 6, 14), date(2024, 6, 17)]) == date(2024, 6, 14)


def test_long_short_charges_costs():
    from trapdoor.forecast import relval as R
    d = pl.DataFrame({"ddate": [Q[0]] * 3, "cik": [1, 2, 3], "s": [0.0, 1.0, 2.0], "ret": [0.0, 0.0, 0.0]})
    assert R.long_short(d, "s")[0] == pytest.approx(-(2 * R.COST + R.BORROW / 4))


def test_split_factor_restates_nav():
    from trapdoor.forecast import relval as R
    p = pl.DataFrame({"date": [date(2024, 4, 4), date(2024, 4, 5), date(2024, 4, 8)], "close": [10.0, 20.2, 20.0], "adjClose": [20.0, 20.2, 20.0]})
    assert R.split_factor(p, date(2024, 3, 31), date(2024, 6, 14)) == pytest.approx(2.0)
    assert R.split_factor(p, date(2024, 4, 5), date(2024, 6, 14)) == 1.0


def test_navlead_partial_ic_finds_signal_beyond_controls():
    from trapdoor.forecast import navlead as N
    rng = np.random.default_rng(3)
    c, s = rng.normal(size=400), rng.normal(size=400)
    g = pl.DataFrame({"c": c, "discount": c + s, "only_c": c + rng.normal(size=400) * 0.1, "both": c - s})
    assert abs(N.partial_ic(g, "only_c", ["c"])) < 0.15
    assert N.partial_ic(g, "both", ["c"]) < -0.8


def test_challenger_refuses_a_part_quarter():
    from trapdoor.forecast import freeze
    px = pl.DataFrame({"date": [date(2026, 12, 17)], "adjClose": [1.0]})
    with pytest.raises(RuntimeError, match="do not reach"):
        freeze.challenger(None, None, date(2026, 9, 30), px, px)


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
