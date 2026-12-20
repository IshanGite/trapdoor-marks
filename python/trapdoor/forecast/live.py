"""Each fund's discount and implied loss at the current price, beside the stored loss forecast.

Only the price side can move during a quarter: loan books are filed once a quarter, 40 to 90 days after it ends.
One request covers every ticker. Prices are held in memory and nothing is written, so no price or anything derived
from it is stored. NAV per share is as last filed: a split since then makes that fund's figure wrong.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import polars as pl

from . import implied

URL = "https://api.tiingo.com/iex/?tickers="


def quotes(tickers: list[str], key: str) -> pl.DataFrame:
    """ticker, price, at. Funds with no quote are left out."""
    req = urllib.request.Request(URL + ",".join(tickers), headers={"Authorization": f"Token {key}"})
    rows = json.load(urllib.request.urlopen(req, timeout=30))
    return pl.DataFrame([(r["ticker"].upper(), float(r["tngoLast"]), r["timestamp"]) for r in rows if r.get("tngoLast")],
                        schema={"ticker": pl.String, "price": pl.Float64, "at": pl.String}, orient="row")


def api_key() -> str | None:
    """From TIINGO_API_KEY or ~/.tachyon/tiingo.env. Never logged."""
    env = Path.home() / ".tachyon" / "tiingo.env"
    return os.environ.get("TIINGO_API_KEY") or (env.read_text().strip().split("=", 1)[1] if env.exists() else None)


def table(funds: pl.DataFrame, forecast: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """`funds`: cik, ticker, navps, nav, investments. `forecast`: cik, forecast_loss, thin."""
    d = implied.implied_loss(funds.with_columns(pl.col("investments").alias("cost")), funds.select("cik", "ticker").join(prices, on="ticker"))
    return d.join(forecast, on="cik", how="left").select("ticker", "price", "premium", "implied_loss", "forecast_loss", "thin", "at").sort("implied_loss", descending=True)


def run(root: Path) -> None:
    funds = pl.read_parquet(root / "data" / "implied.parquet", columns=["cik", "ticker", "navps", "nav", "investments"])
    forecast = pl.read_parquet(root / "data" / "gap.parquet", columns=["cik", "forecast_loss", "thin"])
    key = api_key()
    if not key:
        raise RuntimeError("set TIINGO_API_KEY")
    t = table(funds, forecast, quotes(funds["ticker"].to_list(), key))
    with pl.Config(tbl_rows=60, tbl_cols=8, fmt_str_lengths=30):
        print(t.with_columns((pl.col(c) * 100).round(1) for c in ("premium", "implied_loss", "forecast_loss")))
    print(f"{t.height} of {funds.height} funds quoted; balance sheets as last built by `implied`, forecasts by `gap`")
