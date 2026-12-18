"""Quality gate: does the loan panel add up to what each filer reported?

Identifier-axis members are free text and some filers also tag subtotal or look-through
rows with it, so leaf sums can exceed the reported total. The gate reports the ratio per
filing instead of assuming it is 1, and the panel stage records every filing outside the band."""

from __future__ import annotations

import polars as pl

BAND = (0.97, 1.03)


def reconcile(panel: pl.DataFrame, totals: pl.DataFrame) -> pl.DataFrame:
    leaf = (
        panel.filter(pl.col("is_loan_row"))
        .group_by(["adsh", "ddate"])
        .agg(pl.col("fair_value").sum().alias("leaf_fv"), pl.len().alias("rows"), pl.col("fair_value").is_null().sum().alias("rows_no_fv"))
    )
    out = leaf.join(totals, on=["adsh", "ddate"], how="left").with_columns((pl.col("leaf_fv") / pl.col("reported_fv")).alias("ratio"))
    return out.with_columns(
        pl.when(pl.col("reported_fv").is_null()).then(pl.lit("no_reported_total"))
        .when(pl.col("ratio").is_between(*BAND)).then(pl.lit("ok"))
        .when(pl.col("ratio") > BAND[1]).then(pl.lit("over"))
        .otherwise(pl.lit("under"))
        .alias("status")
    )
