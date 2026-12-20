"""What loss on a listed BDC's loan book is its share price implying?

    implied loss = (NAV per share - price) x shares / investments at fair value
                 = discount to NAV x (net assets / investments)

Leverage matters: the same 20% discount means a smaller asset loss at a more levered fund. This puts the WHOLE discount
on the assets. Fees, dividend expectations, illiquidity and sentiment are in there too, so read it as an upper bound on
the credit loss the market is pricing, not an estimate of it.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from ..marks.panel import _READ

TAGS = {"NetAssetValuePerShare": "navps", "StockholdersEquity": "equity", "AssetsNet": "net_assets",
        "InvestmentOwnedAtFairValue": "investments", "InvestmentOwnedAtCost": "cost"}
NAVPS_TOLERANCE = 0.03


def fund_level(extracted: Path, asof: date) -> pl.DataFrame:
    """Undimensioned balance-sheet facts at `asof`, from the first filing that reports on that period."""
    num = (pl.scan_csv(extracted / "num.tsv", **_READ)
           .filter(pl.col("tag").is_in(list(TAGS)) & (pl.col("dimn") == "0") & (pl.col("qtrs") == "0") & (pl.col("ddate") == f"{asof:%Y%m%d}"))
           .select("adsh", pl.col("tag").replace_strict(TAGS).alias("c"), pl.col("value").cast(pl.Float64, strict=False).alias("v"))
           .drop_nulls().collect().pivot(on="c", index="adsh", values="v", aggregate_function="first"))
    for c in TAGS.values():
        if c not in num.columns:
            num = num.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    sub = pl.read_csv(extracted / "sub.tsv", **_READ).filter(pl.col("period") == f"{asof:%Y%m%d}").select(
        "adsh", pl.col("cik").cast(pl.Int64), "name", "form", pl.col("filed").str.to_date("%Y%m%d"))
    return (num.join(sub, on="adsh").with_columns(pl.coalesce("net_assets", "equity").alias("nav"))
            .sort("cik", "filed", "adsh").unique("cik", keep="first", maintain_order=True).drop("equity", "net_assets"))


def implied_loss(funds: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """`funds` needs navps, nav, investments, cost; `prices` needs cik, ticker, price."""
    d = funds.join(prices, on="cik").filter((pl.col("navps") > 0) & (pl.col("nav") > 0) & (pl.col("investments") > 0))
    return d.with_columns((pl.col("price") / pl.col("navps") - 1).alias("premium"), (pl.col("investments") / pl.col("nav")).alias("assets_per_nav"),
                          (pl.col("investments") / pl.col("cost") - 1).alias("already_marked")).with_columns(
        (-pl.col("premium") / pl.col("assets_per_nav")).alias("implied_loss")).sort("implied_loss", descending=True)


def common_tickers(sec_json: dict, ciks: list[int]) -> pl.DataFrame:
    """cik -> common-stock ticker. SEC's company_tickers_exchange.json lists the common first, then baby bonds and
    preferreds (CION before CICB), so file order decides. Alphabetical order picks a $25 bond."""
    t = pl.DataFrame(sec_json["data"], schema=sec_json["fields"], orient="row")
    return (t.filter(pl.col("exchange").is_in(["NYSE", "Nasdaq", "CBOE"]) & pl.col("cik").is_in(ciks))
            .unique("cik", keep="first", maintain_order=True).select(pl.col("cik").cast(pl.Int64), "ticker"))


def combine(parts: list[pl.DataFrame]) -> pl.DataFrame:
    """Early filers (Ares, Hercules) land in the previous monthly file. First filing wins."""
    return pl.concat(parts, how="diagonal_relaxed").sort("cik", "filed", "adsh").unique("cik", keep="first", maintain_order=True)
