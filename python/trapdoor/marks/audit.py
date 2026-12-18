"""How often is a cross-manager match the same company? Two independent checks.

1. Maturity agreement (automatic, all pairs where both sides tag maturity). Maturity is NOT used by the matcher,
   so it is an independent witness: two lenders in the same unitranche or term loan report the same maturity date
   (to within a quarter). Disagreement does not prove a false match (one lender may hold only the revolver, which
   often matures earlier), so the agreement rate is a LOWER bound on precision among pairs that can be checked.
2. Review sample (manual). A stratified sample of pairs written to CSV with every raw identifier on both sides;
   a reviewer marks each same / different / unsure under the rubric in LABELLING.md. Strata oversample the large
   disagreements (range > 5 pts), because a false match manufactures a large range and those pairs carry the claims.
"""

from __future__ import annotations

import itertools

import polars as pl

MATURITY_WINDOW_DAYS = 92


def pairs(prices: pl.DataFrame) -> pl.DataFrame:
    """Every (date, borrower, manager_a < manager_b) pair with both prices."""
    p = prices.select("ddate", "key", "manager", "price", "spread", "example_ident", "example_fund")
    j = p.join(p, on=["ddate", "key"], suffix="_b").filter(pl.col("manager") < pl.col("manager_b"))
    return j.with_columns((pl.col("price") - pl.col("price_b")).abs().alias("gap"))


def maturity_agreement(debt: pl.DataFrame, prs: pl.DataFrame) -> pl.DataFrame:
    """Per pair: do both managers tag a maturity, and does any maturity agree within the window?"""
    mats = (debt.drop_nulls("maturity").group_by(["ddate", "key", "manager"])
            .agg(pl.col("maturity").unique().alias("mats")))
    j = (prs.join(mats, on=["ddate", "key", "manager"], how="left")
         .join(mats.rename({"manager": "manager_b", "mats": "mats_b"}), on=["ddate", "key", "manager_b"], how="left"))

    def agree(a, b) -> bool | None:
        if a is None or b is None or len(a) == 0 or len(b) == 0:
            return None
        return any(abs((x - y).days) <= MATURITY_WINDOW_DAYS for x, y in itertools.product(a, b))

    flags = [agree(a, b) for a, b in zip(j["mats"].to_list(), j["mats_b"].to_list())]
    return j.with_columns(pl.Series("maturity_agrees", flags, dtype=pl.Boolean)).drop("mats", "mats_b")


def review_sample(prs: pl.DataFrame, debt: pl.DataFrame, n_random: int = 120, n_wide: int = 120, seed: int = 7) -> pl.DataFrame:
    """Stratified sample with all raw identifiers per side, for manual review."""
    wide = prs.filter(pl.col("gap") > 5)
    rest = prs.filter(pl.col("gap") <= 5)
    s = pl.concat([
        rest.sample(min(n_random, rest.height), seed=seed).with_columns(pl.lit("gap<=5").alias("stratum")),
        wide.sample(min(n_wide, wide.height), seed=seed).with_columns(pl.lit("gap>5").alias("stratum")),
    ])
    idents = debt.group_by(["ddate", "key", "manager"]).agg(
        pl.col("ident").unique().sort().str.join(" || ").alias("idents"),
        pl.col("maturity").drop_nulls().unique().sort().cast(pl.String).str.join(",").alias("maturities"))
    s = (s.join(idents, on=["ddate", "key", "manager"], how="left")
         .join(idents.rename({"manager": "manager_b", "idents": "idents_b", "maturities": "maturities_b"}), on=["ddate", "key", "manager_b"], how="left"))
    return s.with_columns(pl.lit(None, pl.String).alias("label"), pl.lit(None, pl.String).alias("note")).select(
        "stratum", "ddate", "key", "manager", "manager_b", "price", "price_b", "gap", "spread", "spread_b",
        "maturities", "maturities_b", "idents", "idents_b", "label", "note")
