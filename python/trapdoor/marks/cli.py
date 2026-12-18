"""trapdoor-marks: fetch SEC BDC data sets and build the loan panel.

  trapdoor-marks build [KEY ...]    fetch the pinned files (if needed), extract, build panel + quality tables
  trapdoor-marks quality            summarise reconciliation across everything built
  trapdoor-marks loans              write loans.parquet (reconciled filings only) + exclusions.parquet
  trapdoor-marks advisers           read each BDC's investment adviser from its latest filing -> advisers.parquet
  trapdoor-marks dispersion         write manager_prices.parquet + dispersion.parquet (borrower-level, cross-manager)
  trapdoor-marks research           Q1-Q4 (house style, who moves, disagreement -> markdown, stale marks) -> results/
  trapdoor-marks leadlag            exploratory: repaired inputs, peer-mark tests, walk-forward, attrition, power
  trapdoor-marks verify             check the registry chain and that M1's spec and code are the registered ones
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from datetime import date
from pathlib import Path

import polars as pl

from . import advisers, ingest, loans, match, panel, quality

OUT = ingest.DATA / "bdc"
ROOT = Path(__file__).resolve().parents[3]

# No data after this balance-sheet date enters any table, and no forward change is computed from a start date on or
# after the first confirmatory date of M1. Raising either one is part of evaluating the registered test.
DATA_CUTOFF = date(2026, 6, 30)
CONFIRMATORY_START = date(2026, 3, 31)


def build(keys: list[str] | None) -> None:
    zips = ingest.fetch(keys or None)
    (OUT / "panel").mkdir(parents=True, exist_ok=True)
    (OUT / "quality").mkdir(parents=True, exist_ok=True)
    for z in zips:
        key = z.stem
        tmp = Path(tempfile.mkdtemp(prefix=f"bdc-{key}-"))
        try:
            ingest.extract(z, tmp)
            p = panel.build(tmp)
            q = quality.reconcile(p, panel.reported_totals(tmp))
            p.write_parquet(OUT / "panel" / f"{key}.parquet")
            q.write_parquet(OUT / "quality" / f"{key}.parquet")
            print(f"{key}: {p.height:,} loan-rows, {p['adsh'].n_unique()} filings, gate {dict(q['status'].value_counts().iter_rows())}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def make_loans() -> None:
    p = pl.read_parquet(OUT / "panel" / "*.parquet").filter(pl.col("ddate") <= DATA_CUTOFF)
    q = pl.read_parquet(OUT / "quality" / "*.parquet")
    ln, ledger = loans.split(p, q)
    ln.write_parquet(OUT / "loans.parquet")
    ledger.write_parquet(OUT / "exclusions.parquet")
    print(f"loans: {ln.height:,} rows, {ln['cik'].n_unique()} BDCs, {ln['ddate'].n_unique()} dates")
    print(ledger["reason"].str.replace(r"_x\d+$", "_xK").value_counts().sort("count", descending=True))


def make_advisers() -> None:
    from .._shared.sec import SecClient
    df = advisers.build(str(OUT / "panel" / "*.parquet"), SecClient(), OUT / "advisers.parquet")
    print(f"{df.height} BDCs, {df['firm'].n_unique()} firms")
    print(df["firm_source"].value_counts().sort("count", descending=True))


def firm_map() -> dict[int, str]:
    """cik -> manager firm. A local `advisers` run wins; otherwise the committed snapshot, so results do not
    depend on whichever filing happens to be latest on the day of the rebuild."""
    f = OUT / "advisers.parquet"
    df = pl.read_parquet(f) if f.exists() else pl.read_csv(ROOT / "reference" / "advisers.csv")
    return dict(df.select("cik", "firm").iter_rows())


def make_dispersion() -> None:
    pr = match.lender_prices(pl.read_parquet(OUT / "loans.parquet"), firm_map())
    d = match.dispersion(pr)
    OUT.mkdir(parents=True, exist_ok=True)
    pr.write_parquet(OUT / "manager_prices.parquet")
    d.write_parquet(OUT / "dispersion.parquet")
    print(f"{pr.height:,} manager-level prices ({pr['manager'].n_unique()} managers); {d.height:,} borrower-dates marked by >=2 managers")


RESULTS = Path(__file__).resolve().parents[3] / "results"


def make_research() -> None:
    import json
    from datetime import datetime, timezone

    from . import research as R
    pr = pl.read_parquet(OUT / "manager_prices.parquet")
    disp = pl.read_parquet(OUT / "dispersion.parquet")
    pr = pr.filter(pl.col("ddate") <= DATA_CUTOFF)
    p = R.quarterly(pr)
    eff, persist = R.house_style(p)
    # one-quarter-ahead questions (Q2, Q4): start dates strictly before the confirmatory sample
    p1 = p.filter(pl.col("ddate") <= CONFIRMATORY_START)
    ev = R.high_marker_follows(pr)
    lift = R.stratified_lift(ev)
    grid = []
    for drop in (3.0, 5.0, 10.0):
        for h in (2, 4):
            s = R.stratified_lift(R.high_marker_follows(pr, drop=drop, horizon_q=h), draws=200)
            grid.append({"drop": drop, "horizon_q": h, "n": s["n"], "lift": s["lift"], "ci95": s["lift_ci95"]})
    subs = {}
    for name, f in [("excluding_audax", ev.filter(pl.col("manager") != "Audax")), ("start_2021_2023", ev.filter(pl.col("ddate") < pl.date(2024, 1, 1))),
                    ("start_2024_on", ev.filter(pl.col("ddate") >= pl.date(2024, 1, 1))), ("three_plus_managers", ev.filter(pl.col("n_mgr") >= 3))]:
        s = R.stratified_lift(f, draws=200)
        subs[name] = {"n": s["n"], "lift": s["lift"], "ci95": s["lift_ci95"]}
    q = disp.filter(R.QUARTER_END)
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dispersion": {"borrower_dates": q.height, "managers": pr["manager"].n_unique(), "median_range": q["range"].median(),
                       "share_gt5": (q["range"] > 5).mean(), "share_gt10": (q["range"] > 10).mean(),
                       "three_plus": {"n": q.filter(pl.col("lenders") >= 3).height, "median_range": q.filter(pl.col("lenders") >= 3)["range"].median(),
                                      "share_gt5": (q.filter(pl.col("lenders") >= 3)["range"] > 5).mean()}},
        "q1_house_style": {"effects": eff.to_dicts(), "persistence": persist},
        "q2_who_moves": {"gap_ge2": R.who_moves_summary(R.who_moves(p1, 2.0)), "gap_ge5": R.who_moves_summary(R.who_moves(p1, 5.0))},
        "q3_disagreement_predicts_markdown": {"primary": lift, "naive_consensus_auc": R.predictive(R.markdown_events(pr)), "grid": grid, "subsamples": subs},
        "q4_stale": R.stale(p1).filter(pl.col("opportunities") >= 30).to_dicts(),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "marks_results.json").write_text(json.dumps(R.clean(out), indent=1, default=str))
    by_date = q.group_by("ddate").agg(pl.len().alias("borrowers"), pl.col("range").median().alias("median_range"),
                                      (pl.col("range") > 5).mean().alias("share_gt5"), pl.col("median").median().alias("median_price")).sort("ddate")
    by_date.write_csv(RESULTS / "dispersion_by_quarter.csv")
    eff.write_csv(RESULTS / "house_style.csv")
    print(json.dumps(R.clean({"lift": lift["lift"], "ci": lift["lift_ci95"], "persistence": persist}), default=str))


def make_leadlag() -> None:
    from . import leadlag
    leadlag.run(OUT, RESULTS, firm_map())


def verify() -> None:
    from .._shared import prereg
    reg = prereg.Registry(ROOT / "registry" / "registry.jsonl")
    prereg.require_registered("M1", reg, ROOT / "specs")
    print(f"M1 spec and code match the registry. head {reg.head()}")


def summarise() -> None:
    q = pl.read_parquet(OUT / "quality" / "*.parquet").unique(["adsh", "ddate"])
    print(q["status"].value_counts().sort("count", descending=True))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="trapdoor-marks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("keys", nargs="*")
    sub.add_parser("quality")
    sub.add_parser("loans")
    sub.add_parser("advisers")
    sub.add_parser("dispersion")
    sub.add_parser("research")
    sub.add_parser("leadlag")
    sub.add_parser("verify")
    a = ap.parse_args(argv)
    {"build": lambda: build(a.keys), "quality": summarise, "loans": make_loans, "advisers": make_advisers, "dispersion": make_dispersion, "research": make_research, "leadlag": make_leadlag, "verify": verify}[a.cmd]()


if __name__ == "__main__":
    main()
