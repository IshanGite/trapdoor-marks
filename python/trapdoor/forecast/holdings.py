"""Rows to leave out of a fund's current book before its forecast is summed.

- A second schedule. Some filers list a joint venture's loans with the same tags as their own, so the rows add to far
  more than the investments on the balance sheet. The fund's own rows are the ones carrying a tag the venture's lack,
  and they are kept only if they add back to the reported figure.
- Principal in a foreign currency. Price is fair value / principal, which means nothing across two currencies.

Used by `gap` for the current book. Training data and F1's loan population are not changed.
"""

from __future__ import annotations

import tempfile
import zipfile
from datetime import date
from pathlib import Path

import polars as pl

from ..marks.panel import _IDENT, _READ

OVER, MATCH = 1.25, 0.02
OWN_TAGS = ("Investment Owned, Net Assets, Percentage", "Investment, Industry Sector [Extensible Enumeration]", "Investment, Issuer Affiliation [Extensible Enumeration]")
_AXIS = "Investment, Identifier Axis"


def second_schedule(rows: pl.DataFrame, tags: pl.DataFrame, investments: float) -> list[str]:
    """`rows`: ident, fair_value for one filing. `tags`: ident plus any of `OWN_TAGS`. Returns the idents to drop."""
    if rows["fair_value"].sum() <= OVER * investments:
        return []
    for c in OWN_TAGS:
        if c not in tags.columns:
            continue
        own = rows.join(tags.filter(pl.col(c).is_not_null()), on="ident", how="semi")
        if abs(own["fair_value"].sum() / investments - 1) <= MATCH:
            return rows.join(own, on="ident", how="anti")["ident"].to_list()
    return []


def current_rows(panel: pl.DataFrame, asof: date) -> pl.DataFrame:
    """Loan rows with a cost, from the first filing of each fund that reports `asof` as its own period."""
    d = panel.filter((pl.col("ddate") == asof) & (pl.col("period") == asof))
    first = d.select("cik", "filed", "adsh").unique().sort("cik", "filed", "adsh").unique("cik", keep="first", maintain_order=True)
    return d.join(first.select("cik", "adsh"), on=["cik", "adsh"]).filter(pl.col("is_loan_row") & pl.col("cost").is_not_null()).unique(["adsh", "ident"], keep="first", maintain_order=True)


def read_zip(z: Path, asof: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(tags by adsh and ident, adsh and ident whose principal is not in dollars) at `asof`."""
    day = f"{asof:%Y-%m-%d}"
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(z) as f:
        members = {Path(n).name: n for n in f.namelist()}
        for n in ("soi.tsv", "num.tsv"):
            (Path(tmp) / n).write_bytes(f.read(members[n]))
        soi = pl.scan_csv(Path(tmp) / "soi.tsv", separator="\t", infer_schema=False, quote_char=None, truncate_ragged_lines=True)
        cols = [c for c in OWN_TAGS if c in soi.collect_schema().names()]
        tags = soi.filter((pl.col("ddate") == day) & pl.col(_AXIS).is_not_null()).select("adsh", pl.col(_AXIS).alias("ident"), *cols).collect()
        foreign = (pl.scan_csv(Path(tmp) / "num.tsv", **_READ)
                   .filter((pl.col("tag") == "InvestmentOwnedBalancePrincipalAmount") & (pl.col("uom") != "USD") & (pl.col("ddate") == f"{asof:%Y%m%d}"))
                   .select("adsh", pl.col("segments").str.extract(_IDENT, 1).alias("ident")).drop_nulls().unique().collect())
    return tags, foreign


def exclusions(panel: pl.DataFrame, implied: pl.DataFrame, zips: list[Path], asof: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(rows to drop as adsh, ident, ddate; per fund the ratio of remaining rows to reported investments)."""
    parts = [read_zip(z, asof) for z in zips]
    tags = pl.concat([t for t, _ in parts], how="diagonal_relaxed").unique(["adsh", "ident"], keep="first")
    foreign = pl.concat([f for _, f in parts]).unique()
    rows = current_rows(panel, asof)
    drop, ratios = [foreign], []
    for cik, investments in implied.select("cik", "investments").iter_rows():
        r = rows.filter(pl.col("cik") == cik)
        if not r.height:
            continue
        adsh = r["adsh"][0]
        second = second_schedule(r.select("ident", "fair_value"), tags.filter(pl.col("adsh") == adsh), investments)
        drop.append(pl.DataFrame({"adsh": [adsh] * len(second), "ident": second}, schema={"adsh": pl.String, "ident": pl.String}))
        kept = r.filter(~pl.col("ident").is_in(second))
        ratios.append((cik, kept["fair_value"].sum() / investments, len(second)))
    return (pl.concat(drop).unique().with_columns(pl.lit(asof).alias("ddate")),
            pl.DataFrame(ratios, schema=["cik", "holdings_ratio", "second_schedule_rows"], orient="row"))
