"""What loss on a listed BDC's loan book is its share price implying?

    implied loss = (NAV per share - price) x shares / investments at fair value
                 = discount to NAV x (net assets / investments)

Leverage matters: the same 20% discount means a smaller asset loss at a more levered fund. This puts the WHOLE discount
on the assets. Fees, dividend expectations, illiquidity and sentiment are in there too, so read it as an upper bound on
the credit loss the market is pricing, not an estimate of it.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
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


class Tiingo:
    """Daily prices, cached on disk. The key is read from TIINGO_API_KEY or ~/.tachyon/tiingo.env and never logged."""

    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        env = Path.home() / ".tachyon" / "tiingo.env"
        self._key = os.environ.get("TIINGO_API_KEY") or (env.read_text().strip().split("=", 1)[1] if env.exists() else None)

    def daily(self, ticker: str, start: date, end: date) -> pl.DataFrame | None:
        """None if Tiingo does not know the ticker. Raises on a rate limit, so a partial run is never silent."""
        f = self.cache / f"{ticker}_{start}_{end}.parquet"
        if f.exists():
            return pl.read_parquet(f)
        if not self._key:
            raise RuntimeError("set TIINGO_API_KEY")
        req = urllib.request.Request(f"https://api.tiingo.com/tiingo/daily/{ticker}/prices?startDate={start}&endDate={end}", headers={"Authorization": f"Token {self._key}"})
        try:
            rows = json.load(urllib.request.urlopen(req, timeout=30))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise RuntimeError(f"Tiingo returned {e.code} for {ticker}") from None
        if not rows:
            return None
        d = pl.DataFrame(rows, infer_schema_length=None).select(pl.col("date").str.slice(0, 10).str.to_date(), pl.col("close").cast(pl.Float64), pl.col("adjClose").cast(pl.Float64), pl.col("volume").cast(pl.Float64))
        d.write_parquet(f)
        return d


def common_tickers(sec_json: dict, ciks: list[int]) -> pl.DataFrame:
    """cik -> common-stock ticker. SEC's company_tickers_exchange.json lists the common first, then baby bonds and
    preferreds (CION before CICB), so file order decides. Alphabetical order picks a $25 bond."""
    t = pl.DataFrame(sec_json["data"], schema=sec_json["fields"], orient="row")
    return (t.filter(pl.col("exchange").is_in(["NYSE", "Nasdaq", "CBOE"]) & pl.col("cik").is_in(ciks))
            .unique("cik", keep="first", maintain_order=True).select(pl.col("cik").cast(pl.Int64), "ticker"))


def combine(parts: list[pl.DataFrame]) -> pl.DataFrame:
    """Early filers (Ares, Hercules) land in the previous monthly file. First filing wins."""
    return pl.concat(parts, how="diagonal_relaxed").sort("cik", "filed", "adsh").unique("cik", keep="first", maintain_order=True)
