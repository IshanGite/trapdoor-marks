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
from . import model, nowcast, positions as P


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
        out = out.with_columns(pl.Series(f"p_markdown_{h}q", p[which]).round(6), pl.Series(f"p_baserate_{h}q", p["base"]).round(6))
        meta["horizons"][str(h)] = {"training_rows": tr.height, "training_events": int(tr["y"].sum()), "last_training_start": str(tr["ddate"].max()), "mean_p": float(p[which].mean())}
    return out, meta


def challenger(panel: pl.DataFrame, quality: pl.DataFrame, asof: date, loans: pl.DataFrame, equity: pl.DataFrame) -> pl.Series:
    """One-quarter `nowcast` probabilities in the row order of `book`. Needs the whole outcome quarter's returns."""
    end = pl.DataFrame({"d": [asof]}).select(P.qend(pl.col("d"), 1))["d"][0]
    if min(loans["date"].max(), equity["date"].max()) < end:   # strict on weekends too: run it once a later trading day exists
        raise RuntimeError(f"prices do not reach {end}; a part-quarter return is not the specified input")
    b, tr = book(panel, quality, asof), training(panel, quality, asof, 1)
    labels = nowcast.software_labels(P.schedules(panel, quality, asof))
    p = nowcast.predict(nowcast.attach(tr, labels, loans, equity), nowcast.attach(b, labels, loans, equity).sort("cik", "borrower"))
    return pl.Series("p_challenger_1q", p["nowcast"]).round(6)


def fund_ranks(signals: pl.DataFrame) -> pl.DataFrame:
    """`signals` has cik, ticker, log_prem, nav_prev, nav_prev3. Rank 1 is the fund expected to cut NAV most. Ranks only: prices are licensed."""
    d = signals.drop_nulls(["log_prem", "nav_prev", "nav_prev3"]).sort("cik")
    return d.select("cik", "ticker", *[pl.col(c).rank("ordinal").cast(pl.Int64).alias(n) for c, n in (("log_prem", "rank_discount"), ("nav_prev", "rank_nav_1q"), ("nav_prev3", "rank_nav_3q"))])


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
