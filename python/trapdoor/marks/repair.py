"""Exploratory repairs to the inputs, kept OUT of the hash-locked modules that M1 was registered with.

M1's code has four input defects (docs/ERRATA.md). Each repair here is new code that imports the locked modules
unchanged, so M1 stays exactly as registered and the effect of every repair can be measured side by side.

1. Identifiers of the form "Borrower | Instrument | ..." are not split, so matches disappear in recent quarters.
2. The loan table mixes several filings for one BDC-date, double counting some positions.
3. Some filers report spreads in percent (5.0) and not as a fraction (0.05).
4. A pooled spread of 0/0 is NaN, which the spread-conflict filter treats as a conflict.

The repaired matcher has NOT had a precision review.
"""

from __future__ import annotations

import re

import polars as pl

from . import match
from .panel import facility_class

_LEGAL = re.compile(r"(?i)\b(?:inc|llc|l\.l\.c|lp|l\.p|ltd|limited|corp|corporation|co|company|plc|gmbh|sarl|holdings?|holdco|bidco|buyer|parent|intermediate|midco|topco)\b\.?")
_HEADER = re.compile(r"(?i)debt|investments?\b|loans?\b|\blien\b|stock|controll|affiliat|%|equity|securities")
_PREFIX = re.compile(r"(?i)^investment, (?:un|non-)affiliated issuer, ")


def borrower_ident(ident: str) -> str | None:
    """The identifier cut down to the borrower segment, or None if no segment is safely the borrower.
    Precision over recall: a sector or category header must never become a borrower name."""
    s = _PREFIX.sub("", ident)
    if "|" not in s:
        return s
    parts = [p.strip() for p in s.split("|") if p.strip()]
    for p in parts:
        if _LEGAL.search(p) and not _HEADER.search(p):
            return p
    if len(parts) >= 2 and not _HEADER.search(parts[0]) and match.INSTRUMENT.match(parts[1]):
        return parts[0]
    return None


def one_filing_per_date(panel: pl.DataFrame, quality: pl.DataFrame) -> pl.DataFrame:
    """For each (BDC, balance-sheet date), the loan rows of the FIRST-FILED filing that passes the reconciliation
    gate. This is what was knowable at the time, and the rows reconcile to the filer's total by construction."""
    good = quality.unique(["adsh", "ddate"]).filter(pl.col("status") == "ok").select("adsh", "ddate")
    rows = panel.filter(pl.col("is_loan_row")).join(good, on=["adsh", "ddate"]).unique(["adsh", "ddate", "ident"], keep="first", maintain_order=True)
    first = rows.select("cik", "ddate", "filed", "adsh").unique().sort("cik", "ddate", "filed", "adsh").unique(["cik", "ddate"], keep="first", maintain_order=True)
    return rows.join(first.select("cik", "ddate", "adsh"), on=["cik", "ddate", "adsh"]).with_columns(facility_class(pl.col("ident")).alias("facility_class"))


def fix_spreads(loans: pl.DataFrame) -> pl.DataFrame:
    """A spread above 0.3 (3,000 bp) on a loan is read as percent units."""
    return loans.with_columns(pl.when(pl.col("spread") > 0.3).then(pl.col("spread") / 100).otherwise(pl.col("spread")).alias("spread"))


def fix_idents(loans: pl.DataFrame) -> pl.DataFrame:
    ids = loans.select("ident").unique().with_columns(pl.col("ident").map_elements(borrower_ident, return_dtype=pl.String).alias("_b"))
    return loans.join(ids, on="ident").drop_nulls("_b").with_columns(pl.col("_b").alias("ident")).drop("_b")


def lender_prices(loans: pl.DataFrame, firms: dict[int, str] | None = None) -> pl.DataFrame:
    """match.lender_prices with one change: a pooled spread with no principal behind it is null, not NaN."""
    d = match.debt_rows(loans, firms).group_by(["ddate", "key", "manager"], maintain_order=True).agg(
        pl.col("cik").n_unique().alias("funds"),
        pl.col("fair_value").sum().alias("fv"), pl.col("principal").sum().alias("par"), pl.len().alias("facilities"),
        (pl.col("spread") * pl.col("principal")).sum().alias("_n"), pl.col("principal").filter(pl.col("spread").is_not_null()).sum().alias("_d"),
        pl.col("ident").first().alias("example_ident"), pl.col("name").first().alias("example_fund"),
    )
    d = d.with_columns((pl.col("fv") / pl.col("par") * 100).alias("price"), (pl.col("_n") / pl.col("_d")).fill_nan(None).alias("spread")).drop("_n", "_d")
    d = d.filter(pl.col("price").is_between(*match.PRICE_BAND))
    g = ["ddate", "key"]
    n = pl.col("spread").count().over(g)
    spread_range = pl.col("spread").max().over(g) - pl.col("spread").min().over(g)
    far = (pl.col("spread") - pl.col("spread").median().over(g)).abs() > match.SPREAD_TOLERANCE
    conflict = pl.when(n == 2).then(spread_range > match.SPREAD_TOLERANCE).otherwise(far & (n >= 3))
    return d.filter(~conflict.fill_null(False))


def repaired_prices(panel: pl.DataFrame, quality: pl.DataFrame, firms: dict[int, str], cutoff) -> pl.DataFrame:
    loans = one_filing_per_date(panel.filter(pl.col("ddate") <= cutoff), quality)
    return lender_prices(fix_idents(fix_spreads(loans)), firms)
