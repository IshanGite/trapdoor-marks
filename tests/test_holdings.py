import zipfile
from datetime import date

import polars as pl

from trapdoor.forecast import holdings

NA = holdings.OWN_TAGS[0]
ROWS = pl.DataFrame({"ident": ["own a", "own b", "jv a"], "fair_value": [60.0, 40.0, 50.0]})
TAGS = pl.DataFrame({"ident": ["own a", "own b", "jv a"], NA: ["0.1", "0.2", None]})


def test_drops_the_rows_without_the_tag_when_the_rest_reconcile():
    assert holdings.second_schedule(ROWS, TAGS, 100.0) == ["jv a"]


def test_keeps_everything_when_the_excess_is_small():
    assert holdings.second_schedule(ROWS, TAGS, 140.0) == []


def test_keeps_everything_when_no_tag_reconciles():
    assert holdings.second_schedule(ROWS, TAGS, 80.0) == []


def test_reads_tags_and_foreign_principal_from_a_data_set(tmp_path):
    z = tmp_path / "set.zip"
    seg = "InvestmentIdentifierAxis(us-gaap/2026)={}(us-gaap/2026);"
    num = ["adsh\ttag\tuom\tddate\tsegments",
           "1\tInvestmentOwnedBalancePrincipalAmount\tCAD\t20260930\t" + seg.format("maple"),
           "1\tInvestmentOwnedBalancePrincipalAmount\tUSD\t20260930\t" + seg.format("own a")]
    soi = [f"adsh\tddate\tInvestment, Identifier Axis\t{NA}", "1\t2026-09-30\town a\t0.1", "1\t2025-12-31\told\t0.1"]
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("datasets/num.tsv", "\n".join(num) + "\n")
        f.writestr("soi.tsv", "\n".join(soi) + "\n")
    tags, foreign = holdings.read_zip(z, date(2026, 9, 30))
    assert tags["ident"].to_list() == ["own a"]
    assert foreign.to_dicts() == [{"adsh": "1", "ident": "maple"}]
