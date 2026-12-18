from datetime import date
from pathlib import Path

import json
import numpy as np
import polars as pl
import pytest

from trapdoor._shared import prereg
from trapdoor._shared.sec import Download, sha256_file
from trapdoor.marks import cli, ingest, leadlag, match, repair

ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self, body: bytes):
        self.body = body

    def download(self, url, dest):
        dest.write_bytes(self.body)
        return Download(url, dest, sha256_file(dest), len(self.body), None, None)


def pin(tmp_path, body: bytes):
    f = tmp_path / "ref"
    f.write_bytes(body)
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"key": "2025q4", "url": "u", "sha256": sha256_file(f)}) + "\n")


def test_fetch_accepts_only_the_pinned_bytes(tmp_path):
    pin(tmp_path, b"pinned")
    with pytest.raises(ingest.PinMismatch):
        ingest.fetch(client=FakeClient(b"republished"), raw=tmp_path)
    assert not (tmp_path / "2025q4.zip").exists()
    assert ingest.fetch(client=FakeClient(b"pinned"), raw=tmp_path) == [tmp_path / "2025q4.zip"]
    (tmp_path / "2025q4.zip").write_bytes(b"edited")
    with pytest.raises(ingest.PinMismatch):
        ingest.fetch(raw=tmp_path)
    with pytest.raises(KeyError):
        ingest.fetch(["2026_11"], raw=tmp_path)


def test_shipped_manifest_is_complete():
    assert len(ingest.manifest(ROOT / "data" / "raw" / "bdc")) == 23


def test_m1_verifies_and_the_registry_detects_edits(tmp_path):
    reg = prereg.Registry(ROOT / "registry" / "registry.jsonl")
    prereg.require_registered("M1", reg, ROOT / "specs")
    bad = tmp_path / "r.jsonl"
    bad.write_text(reg.path.read_text().replace('"version": 2', '"version": 3'))
    with pytest.raises(prereg.RegistryTampered):
        prereg.Registry(bad).verify()


def test_cutoffs_precede_the_confirmatory_outcomes():
    assert cli.DATA_CUTOFF == leadlag.CUTOFF == date(2026, 6, 30)
    assert leadlag.LAST_START < cli.CONFIRMATORY_START
    with pytest.raises(ValueError):
        leadlag.frame(pl.DataFrame(), last_start=date(2026, 3, 31))


@pytest.mark.parametrize("raw, want", [
    ("KPS Global LLC | First lien senior secured loan", "KPS Global LLC"),
    ("123Dentist, Inc. 1 | Non-Affiliated Issuer", "123Dentist, Inc. 1"),
    ("US Corporate Debt | 1st Lien | Acme Holdings, LLC | Software", "Acme Holdings, LLC"),
    ("Investment, Unaffiliated Issuer, Acme LLC", "Acme LLC"),
    ("Cannabis | Bloom Hold Co.", "Bloom Hold Co."),
    ("Advertising | Tranzact", None),                    # a sector header must never become a borrower
    ("Acme, First lien", "Acme, First lien"),
])
def test_borrower_ident(raw, want):
    assert repair.borrower_ident(raw) == want


def loan(cik, adsh, filed, ident, fv, spread=0.05, ddate=date(2025, 12, 31), rate=None):
    return {"cik": cik, "adsh": adsh, "filed": filed, "ident": ident, "ddate": ddate, "name": f"FUND{cik} X", "is_loan_row": True,
            "fair_value": fv, "cost": 100.0, "principal": 100.0, "spread": spread, "rate": rate, "facility_class": "first_lien"}


def test_one_filing_per_date_takes_the_first_and_does_not_double_count():
    d0, d1 = date(2026, 2, 1), date(2026, 5, 1)
    panel = pl.DataFrame([loan(1, "a", d0, "Acme LLC, First lien", 99.0), loan(1, "b", d1, "Investment, Unaffiliated Issuer, Acme LLC, First lien", 99.0)])
    q = pl.DataFrame({"adsh": ["a", "b"], "ddate": [date(2025, 12, 31)] * 2, "status": ["ok", "ok"]})
    out = repair.one_filing_per_date(panel, q)
    assert out["adsh"].to_list() == ["a"] and out["fair_value"].sum() == 99.0


def test_percent_spreads_are_rescaled():
    d = repair.fix_spreads(pl.DataFrame({"spread": [0.05, 5.0, None]}))
    assert d["spread"].to_list() == [0.05, 0.05, None]


def test_pooling_matches_the_locked_version_and_null_spread_is_not_a_conflict():
    d = date(2025, 12, 31)
    base = [loan(i, "a", d, "Acme LLC, First lien senior secured loan", 90.0 + i) for i in (1, 2, 3)]
    frame = pl.DataFrame(base, schema_overrides={"rate": pl.Float64})
    cols = ["ddate", "key", "manager", "price", "spread"]
    assert repair.lender_prices(frame).select(cols).sort(cols[:3]).equals(match.lender_prices(frame).select(cols).sort(cols[:3]))
    rate_only = pl.DataFrame(base[:2] + [loan(3, "a", d, "Acme LLC, First lien senior secured loan", 93.0, spread=None, rate=0.1)], schema_overrides={"rate": pl.Float64})
    assert repair.lender_prices(rate_only).height == 3
    assert match.lender_prices(rate_only).height == 2          # the defect being repaired


def test_frame_follows_the_high_marker_and_records_vanishing():
    q = [date(2023, 3, 31), date(2023, 6, 30), date(2023, 9, 30), date(2023, 12, 31), date(2024, 3, 31)]
    rows = [(q[0], "k", "A", 99.0), (q[0], "k", "B", 90.0), (q[1], "k", "A", 93.0), (q[1], "k", "B", 90.0),
            (q[0], "j", "A", 99.0), (q[0], "j", "B", 98.0), (q[4], "z", "A", 99.0)]
    prices = pl.DataFrame(rows, schema=["ddate", "key", "manager", "price"], orient="row").with_columns(pl.lit(1.0).alias("par"))
    out = leadlag.frame(prices).sort("key")
    j, k = out.to_dicts()
    assert (k["manager"], k["gap"], k["event"], k["vanished"]) == ("A", 9.0, True, False)
    assert (j["event"], j["vanished"]) == (None, True)


def test_logit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000)])
    y = (rng.random(20000) < 1 / (1 + np.exp(-(X @ np.array([-1.0, 0.7]))))).astype(float)
    assert np.allclose(leadlag.logit(X, y), [-1.0, 0.7], atol=0.06)


def test_marks_above_par_are_treated_as_par():
    df = pl.DataFrame({"own": [100.0, 103.0], "peer": [100.0, 101.0], "n_mgr": [2, 2]})
    for spec in leadlag.SPECS:
        X = leadlag.design(df, True, spec)
        assert np.allclose(X[0], X[1])
