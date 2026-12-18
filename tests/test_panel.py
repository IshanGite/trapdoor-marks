from pathlib import Path

import polars as pl

from trapdoor.marks import panel, quality, sources

HDR = "adsh\ttag\tversion\tddate\tqtrs\tuom\tsegments\tdimn\tvalue\tfootnote\tfootlen\n"


def seg(label):
    return f"InvestmentIdentifierAxis(us-gaap/2025)={label}();"


def num_row(tag, ddate, label, value, dimn=1):
    s = seg(label) if label else ""
    return f"A-1\t{tag}\tus-gaap/2025\t{ddate}\t0\tUSD\t{s}\t{dimn if label else 0}\t{value}\t\t0\n"


def write_dataset(tmp: Path, rows: list[str]) -> Path:
    (tmp / "num.tsv").write_text(HDR + "".join(rows))
    (tmp / "txt.tsv").write_text("adsh\ttag\tversion\tddate\tqtrs\tsegments\tdimn\tvalue\ttxtlen\tfootnote\tfootlen\n"
                                 f"A-1\tInvestmentMaturityDate\tus-gaap/2025\t20250930\t0\t{seg('Acme, First lien')}\t1\t2030-01-31\t10\t\t0\n")
    (tmp / "sub.tsv").write_text("adsh\tcik\tname\tform\tperiod\tfye\tfiled\tinlineurl\nA-1\t123\tTEST BDC\t10-Q\t20250930\t1231\t20251110\thttp://x\n")
    return tmp


def test_tags_not_labels_and_pivot(tmp_path):
    rows = [
        num_row("InvestmentOwnedAtFairValue", "20250930", "Acme, First lien", 97.0),
        num_row("InvestmentOwnedAtCost", "20250930", "Acme, First lien", 99.0),
        num_row("InvestmentOwnedBalancePrincipalAmount", "20250930", "Acme, First lien", 100.0),
        num_row("InvestmentBasisSpreadVariableRate", "20250930", "Acme, First lien", 0.05),
    ]
    p = panel.build(write_dataset(tmp_path, rows))
    r = p.row(0, named=True)
    assert (r["fair_value"], r["cost"], r["principal"], r["spread"]) == (97.0, 99.0, 100.0, 0.05)
    assert str(r["maturity"]) == "2030-01-31" and r["facility_class"] == "first_lien" and r["cik"] == 123


def test_label_with_parentheses_is_parsed(tmp_path):
    rows = [num_row("InvestmentOwnedAtFairValue", "20250930", "Acme-First lien-SOFR(M)", 1.0)]
    assert panel.build(write_dataset(tmp_path, rows))["ident"].to_list() == ["Acme-First lien-SOFR(M)"]


def test_rollup_flagged_and_excluded_from_gate(tmp_path):
    rows = [
        num_row("InvestmentOwnedAtFairValue", "20250930", "Ivy Hill", 2000.0),                       # issuer rollup
        num_row("InvestmentOwnedAtFairValue", "20250930", "Ivy Hill, Member interest", 1900.0),
        num_row("InvestmentOwnedAtCost", "20250930", "Ivy Hill, Member interest", 1700.0),
        num_row("InvestmentOwnedAtFairValue", "20250930", "Kell 1", 100.0),                          # numeric-suffix rollup
        num_row("InvestmentOwnedAtFairValue", "20250930", "Kell, Term loan 1", 100.0),
        num_row("InvestmentOwnedAtCost", "20250930", "Kell, Term loan 1", 100.0),
        num_row("InvestmentOwnedAtFairValue", "20250930", None, 2000.0, dimn=0),                    # reported total (2000 = 1900 + 100)
    ]
    ds = write_dataset(tmp_path, rows)
    p = panel.build(ds)
    assert dict(zip(p["ident"], p["is_rollup"])) == {"Ivy Hill": True, "Ivy Hill, Member interest": False, "Kell 1": True, "Kell, Term loan 1": False}
    q = quality.reconcile(p, panel.reported_totals(ds))
    assert q["status"].to_list() == ["ok"] and q["ratio"][0] == 1.0


def test_sources_discover_both_naming_schemes():
    html = '<a href="/files/x/2025q4_bdc.zip">a</a><a href="/files/x/2026_10_bdc.zip">b</a><a href="/files/x/readme.pdf">c</a>'
    d = sources.discover(html)
    assert sorted(d, key=sources.sort_key) == ["2025q4", "2026_10"] and d["2026_10"].startswith("https://www.sec.gov/")


def test_file_with_no_loan_rows_gives_empty_panel(tmp_path):
    ds = write_dataset(tmp_path, [num_row("InvestmentOwnedAtFairValue", "20250930", None, 5.0, dimn=0)])
    p = panel.build(ds)
    assert p.height == 0 and {"fair_value", "maturity", "is_rollup", "facility_class"} <= set(p.columns)
    assert quality.reconcile(p, panel.reported_totals(ds)).height == 0


def test_lookthrough_cash_and_stray_dates_excluded(tmp_path):
    rows = [
        num_row("InvestmentOwnedAtFairValue", "20250930", "BCRED Emerald JV LP - LP Interest", 100.0),   # the JV stake: a real holding
        num_row("InvestmentOwnedAtFairValue", "20250930", "Epoch Acquisition, Inc., Emerald JV LP", 90.0),  # inside the JV: look-through
        num_row("InvestmentOwnedAtFairValue", "20250930", "Other Cash and Cash Equivalents", 50.0),
        num_row("InvestmentOwnedAtFairValue", "20250930", "Acme, First lien", 10.0),
        num_row("InvestmentOwnedAtFairValue", "20121231", "Ancient, First lien", 7.0),                      # stray old date: dropped
        num_row("InvestmentOwnedAtFairValue", "20261231", "Future, First lien", 7.0),                       # after the period: dropped
        num_row("InvestmentOwnedAtFairValue", "20250930", None, 110.0, dimn=0),
    ]
    ds = write_dataset(tmp_path, rows)
    p = panel.build(ds)
    flags = {r["ident"]: r["is_loan_row"] for r in p.iter_rows(named=True)}
    assert flags == {"BCRED Emerald JV LP - LP Interest": True, "Epoch Acquisition, Inc., Emerald JV LP": False,
                     "Other Cash and Cash Equivalents": False, "Acme, First lien": True}
    q = quality.reconcile(p, panel.reported_totals(ds))
    assert q["status"].to_list() == ["ok"] and q["leaf_fv"][0] == 110.0


def test_exclusion_reasons_and_latest_filing_wins():
    from trapdoor.marks import loans
    assert loans.reason(1.0, "ok") == "included"
    assert loans.reason(3.0000001, "over") == "hierarchy_levels_x3"
    assert loans.reason(1.12, "over") == "overcount_unexplained"
    assert loans.reason(0.7, "under") == "rows_missing"
    assert loans.reason(None, "no_reported_total") == "no_reported_total"
    from datetime import date as d
    cols = dict(cik=1, name="B", form="10-Q", period=d(2025, 9, 30), fye="1231", inlineurl="u", facility_class="first_lien",
                cost=None, principal=None, spread=None, rate=None, pik_rate=None, cash_rate=None, floor=None, pct_net_assets=None, maturity=None,
                max_repeat=1, lag_days=0, is_rollup=False, is_lookthrough=False, is_cash=False, is_loan_row=True)
    panel_df = pl.DataFrame([
        dict(cols, adsh="A", ddate=d(2025, 9, 30), ident="Acme", fair_value=90.0, filed=d(2025, 11, 1)),
        dict(cols, adsh="B", ddate=d(2025, 9, 30), ident="Acme", fair_value=95.0, filed=d(2025, 12, 1)),  # amended later: wins
    ]).with_columns(
        *[pl.col(c).cast(pl.Float64) for c in ("cost", "principal", "spread", "rate", "pik_rate", "cash_rate", "floor", "pct_net_assets")],
        pl.col("maturity").cast(pl.Date),
    )
    q = pl.DataFrame({"adsh": ["A", "B"], "ddate": [d(2025, 9, 30)] * 2, "leaf_fv": [90.0, 95.0], "rows": [1, 1], "rows_no_fv": [0, 0],
                      "reported_fv": [90.0, 95.0], "ratio": [1.0, 1.0], "status": ["ok", "ok"]})
    ln, ledger = loans.split(panel_df, q)
    assert ln["fair_value"].to_list() == [95.0] and ledger.height == 2


def test_rollup_with_footnote_marker(tmp_path):
    rows = [
        num_row("InvestmentOwnedAtFairValue", "20250930", "SLF LLC(c)", 400.0),
        num_row("InvestmentOwnedAtFairValue", "20250930", "SLF LLC, Subordinated loan(c)", 250.0),
        num_row("InvestmentOwnedAtCost", "20250930", "SLF LLC, Subordinated loan(c)", 240.0),
        num_row("InvestmentOwnedAtFairValue", "20250930", "SLF LLC, LLC interest(c)", 150.0),
        num_row("InvestmentOwnedAtCost", "20250930", "SLF LLC, LLC interest(c)", 140.0),
    ]
    p = panel.build(write_dataset(tmp_path, rows))
    assert dict(zip(p["ident"], p["is_rollup"]))["SLF LLC(c)"] is True and p["is_rollup"].sum() == 1


def test_borrower_keys():
    from trapdoor.marks.match import borrower_key as k
    assert k("ACR Group Borrower, LLC, First lien senior secured loan 2") == "acr"
    assert k("Guidehouse, Inc.") == "guidehouse"
    assert k("Wellington Bidco Inc. and Wellington TopCo LP, First lien senior secured loan") == "wellington wellington"
    assert k("Epoch Acquisition, Inc., First lien senior secured revolving loan(c)") == "epoch"
    assert k("Acme Corp, First Lien") == k("ACME CORPORATION") == "acme"
    assert k("AB") is None  # too short to be an identity


def test_manager_collapse_and_template_rejection():
    from trapdoor.marks.match import borrower_key as k, manager_key as m
    assert m("GOLUB CAPITAL BDC 4, INC.") == m("GOLUB CAPITAL DIRECT LENDING CORP") == "golub"
    assert m("BLUE OWL CREDIT INCOME CORP.") == m("BLUE OWL TECHNOLOGY FINANCE CORP.") == "blue owl"
    assert m("NORTH HAVEN PRIVATE INCOME FUND LLC") == m("MORGAN STANLEY DIRECT LENDING FUND") == "morgan stanley"
    assert m("GLADSTONE CAPITAL CORP") == m("GLADSTONE INVESTMENT CORPORATIONDE")
    assert m("ARES CAPITAL CORP") != m("HPS CORPORATE LENDING FUND")
    assert k("Investments-non-controlled/non-affiliated Debt Investments Health Care Providers Services Heartland Veterinary Investment First Lien Debt") is None


def test_lender_prices_filters_par_artefacts_and_distinct_companies():
    from datetime import date as d
    from trapdoor.marks import match

    def row(fund, cik, ident, fv, par, cost, spread):
        return dict(ddate=d(2025, 9, 30), cik=cik, name=fund, ident=ident, fair_value=fv, principal=par, cost=cost, spread=spread,
                    rate=0.1, facility_class="first_lien")
    loans = pl.DataFrame([
        row("ALPHA FUND", 1, "Acme Corp, First lien", 98.0, 100.0, 99.0, 0.05),
        row("BETA FUND", 2, "Acme, Inc., First lien", 97.0, 100.0, 99.0, 0.052),
        row("GAMMA FUND", 3, "Acme LLC, First lien", 49.0, 100.0, 49.0, 0.05),   # par is 2x cost: artefact, dropped
        row("DELTA FUND", 4, "Acme Bidco, First lien", 90.0, 100.0, 98.0, 0.09),         # spread 400bp away: a different company
    ])
    pr = match.lender_prices(loans)
    assert sorted(pr["manager"].to_list()) == ["alpha", "beta"]
    d_ = match.dispersion(pr)
    assert d_.height == 1 and abs(d_["range"][0] - 1.0) < 1e-9


def test_two_lender_spread_conflict_is_dropped():
    from datetime import date as d
    from trapdoor.marks import match

    def row(fund, cik, ident, spread):
        return dict(ddate=d(2025, 9, 30), cik=cik, name=fund, ident=ident, fair_value=99.0, principal=100.0, cost=100.0, spread=spread,
                    rate=0.1, facility_class="first_lien")
    # 105 bp apart: each is within 100 bp of the median of two, but together they are not the same company
    two = match.lender_prices(pl.DataFrame([row("ALPHA FUND", 1, "Astra Bidco Limited, First lien", 0.0571), row("BETA FUND", 2, "Astra Bidco Ltd, First lien", 0.0676)]))
    assert two.height == 0
    ok = match.lender_prices(pl.DataFrame([row("ALPHA FUND", 1, "Astra Bidco Limited, First lien", 0.0571), row("BETA FUND", 2, "Astra Bidco Ltd, First lien", 0.0600)]))
    assert ok.height == 2


def test_different_shell_words_split_the_key():
    """Review set v1: every false match was two companies sharing a first word behind different deal shells."""
    from datetime import date as d
    from trapdoor.marks import match

    def row(fund, cik, ident):
        return dict(ddate=d(2025, 9, 30), cik=cik, name=fund, ident=ident, fair_value=99.0, principal=100.0, cost=100.0, spread=0.06,
                    rate=0.1, facility_class="first_lien")
    p = match.lender_prices(pl.DataFrame([row("ALPHA FUND", 1, "Maverick Acquisition, Inc., First lien"), row("BETA FUND", 2, "Maverick Bidco Inc., First lien"),
                                          row("GAMMA FUND", 3, "Plasma Buyer LLC, One stop 1"), row("DELTA FUND", 4, "Plasma Buyer, LLC 2")]))
    assert sorted(p["key"].unique()) == ["maverick |acquisition", "maverick |bidco", "plasma"]
    assert match.dispersion(p)["key"].to_list() == ["plasma"]


def test_unsecured_debt_is_not_first_lien():
    from trapdoor.marks.panel import facility_class
    df = pl.DataFrame({"i": ["Lucky Bucks Holdings LLC., Unsecured Debt", "X, Secured Debt 1", "Y, Senior Secured Notes"]})
    assert df.select(facility_class(pl.col("i")).alias("c"))["c"].to_list() == ["unsecured", "first_lien", "first_lien"]
