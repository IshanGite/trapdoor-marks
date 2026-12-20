"""Share prices and distributions of listed BDCs, as the funds themselves report them to the SEC.

BDC financial highlights state the closing market price at period end and the distributions declared per share. Both are
tagged, so quarter-end prices and total returns need no market-data licence. The cost: one price a quarter, public only
when the filing is, and no trading volume.
"""

from __future__ import annotations

import tempfile
from datetime import date
from pathlib import Path

import polars as pl

from ..marks import ingest
from ..marks.panel import _READ
from . import positions as P

PRICE = ["InvestmentCompanyMarketValuePerShare", "SharePrice"]   # in order of preference; SharePrice is also used for preferred stock
PAID = ["InvestmentCompanyDistributionToShareholdersPerShare", "CommonStockDividendsPerShareDeclared"]
PREMIUM_BAND = (0.15, 2.5)   # price / NAV per share; outside it the tag is a preferred share, an offering price or a unit error
LISTED = ["NYSE", "NASDAQ", "NYSEAMER", "CboeBZX"]   # cover-page exchange codes
MAX_PAID = 0.25              # of the share price, in one quarter; above it the tag is a unit error
SPLIT = (0.6, 1.67)          # price and NAV per share both leaving this band, the same way, in one quarter


def read(extracted: Path) -> pl.DataFrame:
    """Undimensioned price and distribution facts ending on each filing's own period end, from filings whose cover page
    names an exchange. Listing is therefore known as of each filing, and funds since merged or delisted are included."""
    listed = (pl.scan_csv(extracted / "txt.tsv", **_READ).filter((pl.col("tag") == "SecurityExchangeName") & pl.col("value").is_in(LISTED))
              .select("adsh").unique().collect())
    sub = pl.read_csv(extracted / "sub.tsv", **_READ).select("adsh", pl.col("cik").cast(pl.Int64), "period", pl.col("filed").str.to_date("%Y%m%d"))
    return (pl.scan_csv(extracted / "num.tsv", **_READ)
            .filter(pl.col("tag").is_in(PRICE + PAID) & (pl.col("dimn") == "0"))
            .select("adsh", "ddate", "tag", pl.col("qtrs").cast(pl.Int32, strict=False), pl.col("value").cast(pl.Float64, strict=False).alias("v"))
            .drop_nulls().collect().join(listed, on="adsh", how="semi").join(sub, on="adsh").filter(pl.col("ddate") == pl.col("period"))
            .select("adsh", "cik", "filed", pl.col("ddate").str.to_date("%Y%m%d"), "tag", "qtrs", "v"))


def facts(zips: list[Path]) -> pl.DataFrame:
    parts = []
    for z in zips:
        with tempfile.TemporaryDirectory() as tmp:
            parts.append(read(ingest.extract(z, Path(tmp))))
    return pl.concat(parts)


def prices(f: pl.DataFrame, navs: pl.DataFrame) -> pl.DataFrame:
    """cik, ddate, price, price_filed. `navs`: cik, ddate, navps. First filing wins; the preferred tag wins within it."""
    d = f.filter(pl.col("tag").is_in(PRICE) & (pl.col("qtrs") == 0) & (pl.col("v") > 0)).join(navs.select("cik", "ddate", "navps"), on=["cik", "ddate"])
    d = d.filter((pl.col("v") / pl.col("navps")).is_between(*PREMIUM_BAND)).with_columns(pl.col("tag").replace_strict({t: i for i, t in enumerate(PRICE)}, return_dtype=pl.Int32).alias("_o"))
    return (d.sort("cik", "ddate", "filed", "adsh", "_o", "v").unique(["cik", "ddate"], keep="first", maintain_order=True)
            .select("cik", "ddate", pl.col("v").alias("price"), pl.col("filed").alias("price_filed")))


def distributions(f: pl.DataFrame, p: pl.DataFrame) -> pl.DataFrame:
    """cik, ddate, paid: distributions declared in the quarter. Filings give some funds only a year-to-date figure, so
    the quarter is that less the previous quarter's. A quarter that cannot be built is absent, never zero."""
    d = f.filter(pl.col("tag").is_in(PAID) & pl.col("qtrs").is_between(1, 4) & (pl.col("v") >= 0)).with_columns(
        pl.col("tag").replace_strict({t: i for i, t in enumerate(PAID)}, return_dtype=pl.Int32).alias("_o"))
    d = d.sort("cik", "ddate", "qtrs", "filed", "adsh", "_o").unique(["cik", "ddate", "qtrs"], keep="first", maintain_order=True)
    ytd = d.select("cik", "ddate", "qtrs", "v")
    one = ytd.filter(pl.col("qtrs") == 1).select("cik", "ddate", pl.col("v").alias("paid"), pl.lit(0).alias("_r"))
    before = ytd.select("cik", P.qend(pl.col("ddate"), 1).alias("ddate"), (pl.col("qtrs") + 1).alias("qtrs"), pl.col("v").alias("v0"))
    diff = ytd.join(before, on=["cik", "ddate", "qtrs"]).select("cik", "ddate", (pl.col("v") - pl.col("v0")).alias("paid"), pl.col("qtrs").alias("_r")).filter(pl.col("paid") >= -1e-9)
    return pl.concat([one, diff], how="vertical_relaxed").sort("cik", "ddate", "_r").unique(["cik", "ddate"], keep="first", maintain_order=True).drop("_r").join(
        p.select("cik", "ddate", "price"), on=["cik", "ddate"]).filter(pl.col("paid") <= MAX_PAID * pl.col("price")).drop("price")


def splits(p: pl.DataFrame, navs: pl.DataFrame) -> pl.DataFrame:
    """cik, ddate of quarters in which price and NAV per share jumped together: a share split, after which neither is
    comparable with the quarter before. Such quarters are dropped, not restated."""
    d = p.join(navs.select("cik", "ddate", "navps"), on=["cik", "ddate"])
    q = d.join(d.select("cik", P.qend(pl.col("ddate"), 1).alias("ddate"), pl.col("price").alias("p0"), pl.col("navps").alias("n0")), on=["cik", "ddate"])
    a, b = pl.col("price") / pl.col("p0"), pl.col("navps") / pl.col("n0")
    return q.filter(((a < SPLIT[0]) & (b < SPLIT[0])) | ((a > SPLIT[1]) & (b > SPLIT[1]))).select("cik", "ddate")
