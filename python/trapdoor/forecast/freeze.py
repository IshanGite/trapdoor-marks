"""Write a forecast file that can be hashed, published and scored later.

The file is fixed by its inputs: the loan schedules at `asof`, training windows that closed by `asof`, and the code at
one commit. Nothing here reads an outcome after `asof`. Publishing the hash somewhere with a third-party timestamp, before
the next quarter's filings appear, is what makes it a forecast; this module does not do that step.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from datetime import date
from pathlib import Path

import polars as pl

from ..marks import match
from . import funds as F, model, navlead, positions as P, secprice


def book(panel: pl.DataFrame, quality: pl.DataFrame, asof: date) -> pl.DataFrame:
    """Every loan carried at 95+ on `asof`, with features known then."""
    d = P.link(P.schedules(panel, quality, asof))
    return P.features(P.price(d, match.PAR_COST_BAND, need_rate=True)).filter((pl.col("ddate") == asof) & (pl.col("px") >= P.AT_RISK)).sort("cik", "borrower")


def training(panel: pl.DataFrame, quality: pl.DataFrame, asof: date, h: int) -> pl.DataFrame:
    """Labelled starts whose window closed by `asof`. Starts from 2026-03-31 stay out: their outcomes are reserved."""
    cut = min(asof, P.LAST_OPEN_DATE)
    d = P.build(panel, quality, h, last_start=min(asof, P.LAST_OPEN_START), cutoff=cut)
    return model.label(d.filter(P.qend(pl.col("ddate"), h) <= cut))


def forecast(panel: pl.DataFrame, quality: pl.DataFrame, asof: date, horizons: tuple[int, ...] = (1, 4), which: str = "own") -> tuple[pl.DataFrame, dict]:
    b = book(panel, quality, asof)
    out = b.select("cik", pl.col("name").alias("bdc"), "borrower", pl.col("ddate").alias("asof"), pl.col("px").round(4).alias("price"), pl.col("fc").round(4).alias("value_to_cost"), "root")
    meta = {"asof": str(asof), "model": which, "loans": b.height, "bdcs": b["cik"].n_unique(), "horizons": {}}
    for h in horizons:
        tr = training(panel, quality, asof, h)
        p = model.predict(tr, b)
        out = out.with_columns(pl.Series(f"p_markdown_{h}q", p[which]).round(6), pl.Series(f"p_baserate_{h}q", p["base"]).round(6),
                               pl.Series(f"p_challenger_{h}q", p["full"]).round(6))
        meta["horizons"][str(h)] = {"training_rows": tr.height, "training_events": int(tr["y"].sum()), "last_training_start": str(tr["ddate"].max()), "mean_p": float(p[which].mean())}
    return out, meta


def fund_ranks(signals: pl.DataFrame) -> pl.DataFrame:
    """`signals` has cik, ticker, log_prem, nav_prev, nav_prev3. Rank 1 is the fund expected to cut NAV most. """
    d = signals.drop_nulls(["log_prem", "nav_prev", "nav_prev3"]).sort("cik")
    return d.select("cik", "ticker", *[pl.col(c).rank("ordinal").cast(pl.Int64).alias(n) for c, n in (("log_prem", "rank_discount"), ("nav_prev", "rank_nav_1q"), ("nav_prev3", "rank_nav_3q"))])


def run(panel: pl.DataFrame, quality: pl.DataFrame, zips: list[Path], listed: pl.DataFrame, asof: date) -> tuple[pl.DataFrame, dict, pl.DataFrame]:
    """Loan forecasts and fund ranks for one book. Share prices are the funds' own, at `asof`. `listed` is the output of
    `implied` for the same date, which says which funds have a common-stock ticker."""
    if "asof" not in listed.columns or listed["asof"].unique().to_list() != [asof]:
        raise ValueError(f"run `implied --asof {asof}` first; the table of listed funds is for another date")
    out, meta = forecast(panel, quality, asof)
    hist = F.check(F.history(zips)).filter(pl.col("ddate") <= asof)
    px = secprice.prices(secprice.facts(zips), hist)
    return out, meta, fund_ranks(navlead.signals(hist, px, listed.select("cik", "ticker"), asof))


def write(out: pl.DataFrame, meta: dict, inputs: dict[str, str], dest: Path, root: Path, funds: pl.DataFrame | None = None) -> dict:
    """Refuses to overwrite, and refuses uncommitted code: the commit must identify what produced the file."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; a frozen forecast is never rewritten")
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", "python"):
        raise RuntimeError("commit the code first")
    buf = io.BytesIO()
    out.write_csv(buf)
    dest.mkdir(parents=True)
    (dest / "forecast.csv").write_bytes(buf.getvalue())
    if funds is not None:
        (dest / "funds.csv").write_text(funds.write_csv())
        meta = {**meta, "funds": funds.height, "funds_sha256": hashlib.sha256((dest / "funds.csv").read_bytes()).hexdigest()}
    meta = {**meta, "code_commit": git("rev-parse", "HEAD"), "inputs_sha256": dict(sorted(inputs.items())), "forecast_sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
    (dest / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
