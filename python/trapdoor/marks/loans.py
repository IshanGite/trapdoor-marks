"""The analysis-ready loan table, built only from filings that reconcile.

Inclusion rule: a (filing, balance-sheet date) enters the loan table only if its loan rows sum to the
filer's reported total fair value within the quality band. Everything else goes to an exclusion ledger
with a reason, so coverage is a number we report, not an assumption.
"""

from __future__ import annotations

import math

import polars as pl

from .panel import facility_class
from .quality import BAND


def reason(ratio: float | None, status: str) -> str:
    if status == "ok":
        return "included"
    if status == "no_reported_total":
        return "no_reported_total"
    if status == "under":
        return "rows_missing"
    # "over": exact integer multiples mean the filer tagged k hierarchy levels (type, industry, company)
    # on the same axis and every dollar is counted k times.
    if ratio is not None and math.isfinite(ratio):
        k = round(ratio)
        if k >= 2 and abs(ratio - k) / k < 0.01:
            return f"hierarchy_levels_x{k}"
    return "overcount_unexplained"


def split(panel: pl.DataFrame, quality: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """-> (loans, exclusions). Duplicates across overlapping data-set files are dropped, and when a
    (cik, date) is reported in several filings the latest filing wins (10-K/A over 10-K, and so on)."""
    q = (
        quality.unique(["adsh", "ddate"])
        .with_columns(pl.struct(["ratio", "status"]).map_elements(lambda s: reason(s["ratio"], s["status"]), return_dtype=pl.String).alias("reason"))
    )
    meta = panel.select("adsh", "cik", "name", "form", "filed").unique("adsh")
    ledger = q.join(meta, on="adsh", how="left").select("cik", "name", "adsh", "form", "filed", "ddate", "rows", "leaf_fv", "reported_fv", "ratio", "reason")
    good = ledger.filter(pl.col("reason") == "included").select("adsh", "ddate")
    loans = (
        panel.filter(pl.col("is_loan_row"))
        .join(good, on=["adsh", "ddate"], how="inner")
        .sort("filed", descending=True)
        .unique(["cik", "ddate", "ident"], keep="first", maintain_order=True)
        # re-derive so classifier fixes apply without rebuilding every panel file
        .with_columns(facility_class(pl.col("ident")).alias("facility_class"))
    )
    return loans, ledger
