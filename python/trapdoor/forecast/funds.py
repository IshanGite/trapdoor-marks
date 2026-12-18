"""Fund-level balance sheets and book quality through time, as first filed."""

from __future__ import annotations

import tempfile
from pathlib import Path

import polars as pl

from ..marks import ingest, match
from ..marks.panel import _READ
from . import positions as P

TAGS = {"NetAssetValuePerShare": "navps", "StockholdersEquity": "equity", "AssetsNet": "net_assets", "Assets": "assets",
        "InvestmentOwnedAtFairValue": "investments", "InvestmentOwnedAtCost": "cost", "PreferredStockValue": "preferred"}
ASSET_BAND = (0.75, 1.02)   # investments as a share of total assets; outside it the tag is a subtotal or a double count


def read(extracted: Path) -> pl.DataFrame:
    """Undimensioned facts dated at each filing's own period end."""
    sub = pl.read_csv(extracted / "sub.tsv", **_READ).select("adsh", pl.col("cik").cast(pl.Int64), "name", "form", "period", pl.col("filed").str.to_date("%Y%m%d"))
    num = (pl.scan_csv(extracted / "num.tsv", **_READ)
           .filter(pl.col("tag").is_in(list(TAGS)) & (pl.col("dimn") == "0") & (pl.col("qtrs") == "0"))
           .select("adsh", "ddate", pl.col("tag").replace_strict(TAGS).alias("c"), pl.col("value").cast(pl.Float64, strict=False).alias("v")).drop_nulls().collect())
    d = num.join(sub, on="adsh").filter(pl.col("ddate") == pl.col("period"))
    w = d.pivot(on="c", index=["adsh", "cik", "name", "form", "filed", "ddate"], values="v", aggregate_function="first")
    for c in TAGS.values():
        if c not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return w.with_columns(pl.col("ddate").str.to_date("%Y%m%d"), pl.coalesce("net_assets", "equity").alias("nav")).select(
        "adsh", "cik", "name", "form", "filed", "ddate", "navps", "nav", "assets", "investments", "cost", "preferred")


def history(zips: list[Path]) -> pl.DataFrame:
    parts = []
    for z in zips:
        with tempfile.TemporaryDirectory() as tmp:
            parts.append(read(ingest.extract(z, Path(tmp))))
    return pl.concat(parts).sort("cik", "ddate", "filed", "adsh").unique(["cik", "ddate"], keep="first", maintain_order=True)


def check(d: pl.DataFrame) -> pl.DataFrame:
    """`usable` needs a positive NAV and an investments total that fits inside total assets."""
    share = pl.col("investments") / pl.col("assets")
    return d.with_columns(share.alias("inv_share"), (pl.col("navps").gt(0) & pl.col("nav").gt(0) & share.is_between(*ASSET_BAND)).fill_null(False).alias("usable"))


def quality(panel: pl.DataFrame, cutoff) -> pl.DataFrame:
    """Per fund and date, from its own senior loans: value-weighted share marked under 90, share with PIK, value / cost.

    Works on schedule rows, not borrowers: about 15 listed funds write identifiers from which no borrower name can be
    recovered, and a fund-level average does not need one."""
    d = panel.filter(pl.col("is_loan_row") & (pl.col("ddate") == pl.col("period")) & (pl.col("ddate") <= cutoff) & ~pl.col("ident").str.contains(P.STRUCTURED))
    d = d.filter(~pl.col("ident").str.contains(r"(?i)\btotal\b")).unique(["adsh", "ddate", "ident"], keep="first", maintain_order=True)
    d = d.unique(["adsh", "ddate", "fair_value", "cost", "principal"], keep="first", maintain_order=True)   # one loan tagged twice under two labels
    first = d.select("cik", "ddate", "filed", "adsh").unique().sort("cik", "ddate", "filed", "adsh").unique(["cik", "ddate"], keep="first", maintain_order=True)
    d = d.join(first.select("cik", "ddate", "adsh"), on=["cik", "ddate", "adsh"]).filter(
        (pl.col("principal") > 0) & (pl.col("fair_value") >= 0) & (pl.col("cost") > 0) & ~pl.col("facility_class").is_in(match.SENIOR_DEBT_EXCLUDED)
        & (pl.col("principal") / pl.col("cost")).is_between(*P.OUTCOME_BAND)).with_columns((pl.col("fair_value") / pl.col("principal") * 100).alias("px")).filter(pl.col("px") <= 105)
    w = pl.col("fair_value").sum()
    return d.group_by("cik", "ddate").agg((pl.col("fair_value").filter(pl.col("px") < 90).sum() / w).alias("under90"),
                                          (pl.col("fair_value").filter(pl.col("pik_rate").fill_null(0) > 0).sum() / w).alias("pik_share"),
                                          (w / pl.col("cost").sum() - 1).alias("loan_mark"), pl.len().alias("loans"), w.alias("loan_fv"), pl.col("filed").max().alias("loans_filed"))
