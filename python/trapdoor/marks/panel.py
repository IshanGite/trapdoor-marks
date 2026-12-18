"""Turn a BDC data set's num/txt/sub tables into a loan panel: one row per
(filing, balance-sheet date, Investment Identifier member).

Built from XBRL *tag names*, not from the SEC's pivoted soi.tsv: soi.tsv column labels
change with the taxonomy year (the fair-value column is labelled "Initial fair value of
Investment" in the 2025 release and "Investment Owned, Fair Value" is empty), which would
silently break any code that selects columns by label.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

# tag -> panel column
NUM_TAGS = {
    "InvestmentOwnedAtFairValue": "fair_value",
    "InvestmentOwnedAtCost": "cost",
    "InvestmentOwnedBalancePrincipalAmount": "principal",
    "InvestmentBasisSpreadVariableRate": "spread",
    "InvestmentInterestRate": "rate",
    "InvestmentInterestRatePaidInKind": "pik_rate",
    "InvestmentInterestRatePaidInCash": "cash_rate",
    "InvestmentInterestRateFloor": "floor",
    "InvestmentOwnedPercentOfNetAssets": "pct_net_assets",
}
TXT_TAGS = {"InvestmentMaturityDate": "maturity"}

_READ = dict(separator="\t", infer_schema_length=0, quote_char=None, truncate_ragged_lines=True)

# Identifier-only segments look like: InvestmentIdentifierAxis(us-gaap/2025)=<label>(<version>);
# Labels can contain parentheses, e.g. "...SOFR(M)", so anchor on the final "(...);".
_IDENT = r"^InvestmentIdentifierAxis\([^)]*\)=(.*)\([^()]*\);$"

FACILITY_PATTERNS = [  # first match wins; order is most specific first
    ("second_lien", r"(?i)second[- ]lien|2nd[- ]lien"),
    ("unsecured", r"(?i)unsecured"),   # before first_lien: "Unsecured Debt" contains "secured debt"
    ("unitranche", r"(?i)unitranche|one stop|one-stop"),
    ("first_lien", r"(?i)first[- ]lien|1st[- ]lien|senior secured|senior term|secured debt"),
    ("subordinated", r"(?i)subordinated|mezzanine|junior"),
    ("unsecured", r"(?i)senior notes|notes"),
    ("equity", r"(?i)equity|common stock|preferred|warrant|units|membership interest|partnership|LP interest"),
]


def facility_class(col: pl.Expr) -> pl.Expr:
    expr = pl.lit("other")
    for name, pat in reversed(FACILITY_PATTERNS):
        expr = pl.when(col.str.contains(pat)).then(pl.lit(name)).otherwise(expr)
    return expr


_FOOTNOTES = r"(?:\s*\([a-zA-Z0-9]{1,3}\))+$"  # trailing footnote markers: "Blue Owl Credit SLF LLC(c)"


def _stem(s: str) -> str:
    return re.sub(r"\s+\d+$", "", re.sub(_FOOTNOTES, "", s))


def flag_rollups(df: pl.DataFrame) -> pl.DataFrame:
    """Mark issuer-level rollup rows.

    Some filers tag a portfolio company once for its total ("Ivy Hill Asset Management, L.P.")
    and again per instrument ("Ivy Hill Asset Management, L.P., Member interest"). Summing both
    double counts. A row is a rollup when it is a comma-delimited prefix of another row in the
    same filing and date and carries no cost or principal of its own."""
    def prefixes(ident: str) -> list[str]:
        # Filers add a numeric suffix to repeated members ("Acme LLC 1"); parents and children
        # can carry different suffixes, so compare on the stem.
        parts = ident.split(", ")
        return [_stem(", ".join(parts[:i])) for i in range(1, len(parts))]

    parents = (
        df.select("adsh", "ddate", pl.col("ident").map_elements(prefixes, return_dtype=pl.List(pl.String)).alias("ident"))
        .explode("ident")
        .drop_nulls("ident")
        .unique()
        .with_columns(pl.lit(True).alias("_is_parent"))
    )
    return (
        df.with_columns(pl.col("ident").str.replace(_FOOTNOTES, "").str.replace(r"\s+\d+$", "").alias("_stem"))
        .join(parents.rename({"ident": "_stem"}), on=["adsh", "ddate", "_stem"], how="left")
        .with_columns(
            (pl.col("_is_parent").fill_null(False) & pl.col("cost").is_null() & pl.col("principal").is_null() & pl.col("fair_value").is_not_null()).alias("is_rollup")
        )
        .drop("_is_parent", "_stem")
    )


def finish(df: pl.DataFrame) -> pl.DataFrame:
    """Flag non-loan rows, then drop rows dated outside the filing's own period or its comparatives
    (a handful of filers tag stray dates such as acquisition dates or future dates)."""
    df = flag_nonloans(flag_rollups(df))
    df = df.filter(pl.col("lag_days").is_between(0, MAX_COMPARATIVE_DAYS)) if df.height else df
    return df.with_columns((~(pl.col("is_rollup") | pl.col("is_lookthrough") | pl.col("is_cash"))).alias("is_loan_row")).sort(["cik", "ddate", "ident"])


def _empty() -> pl.DataFrame:
    f = pl.Float64
    return pl.DataFrame(schema={
        "adsh": pl.String, "ddate": pl.Date, "ident": pl.String, **{c: f for c in NUM_TAGS.values()},
        "max_repeat": pl.Int64, "maturity": pl.Date, "cik": pl.Int64, "name": pl.String, "form": pl.String,
        "filed": pl.Date, "period": pl.Date, "fye": pl.String, "inlineurl": pl.String, "facility_class": pl.String,
    })


# Rows that are in a Schedule of Investments but are not a lender's own loan mark:
#  * look-through: holdings inside a JV vehicle, listed under the JV ("Epoch Acquisition, Inc., Emerald JV LP").
#    The JV stake itself is a separate row ("BCRED Emerald JV LP - LP Interest"), so these double count.
#  * cash: cash and money-market/treasury sweep lines.
LOOKTHROUGH = r"(?i),\s*[^,]*\b(?:JV|joint venture)\b[^,]*$"
CASH = r"(?i)cash and cash equivalents|cash equivalents|money market|treasury obligations|treasury fund|^cash$"
MAX_COMPARATIVE_DAYS = 460  # prior fiscal year-end shows up as a comparative in each 10-Q/10-K


def flag_nonloans(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("ident").str.contains(LOOKTHROUGH).alias("is_lookthrough"),
        pl.col("ident").str.contains(CASH).alias("is_cash"),
        (pl.col("period") - pl.col("ddate")).dt.total_days().alias("lag_days"),
    )


def build(extracted: Path) -> pl.DataFrame:
    """``extracted`` holds num.tsv, txt.tsv, sub.tsv (see ingest.extract)."""
    keys = ["adsh", "ddate", "ident"]

    def prep(path: Path, tags: dict[str, str], value_cast) -> pl.LazyFrame:
        return (
            pl.scan_csv(path, **_READ)
            .filter(pl.col("tag").is_in(list(tags)) & (pl.col("dimn") == "1") & (pl.col("qtrs") == "0"))
            .with_columns(pl.col("segments").str.extract(_IDENT, 1).alias("ident"))
            .filter(pl.col("ident").is_not_null())
            .with_columns(pl.col("tag").replace_strict(tags).alias("col"), value_cast.alias("v"))
            .select(keys + ["col", "v"])
        )

    num = prep(extracted / "num.tsv", NUM_TAGS, pl.col("value").cast(pl.Float64, strict=False))
    txt = prep(extracted / "txt.tsv", TXT_TAGS, pl.col("value").str.to_date("%Y-%m-%d", strict=False))
    sub = (
        pl.scan_csv(extracted / "sub.tsv", **_READ)
        .select(["adsh", "cik", "name", "form", "filed", "period", "fye", "inlineurl"])
        .with_columns(pl.col("cik").cast(pl.Int64), pl.col("filed").str.to_date("%Y%m%d"), pl.col("period").str.to_date("%Y%m%d"))
    )

    def wide(lf: pl.LazyFrame) -> pl.LazyFrame:
        # A loan tag can be reported twice in one filing (restated or duplicated cells). Keep the
        # last row but count the repeats so the quality gate can report them.
        return lf.group_by(keys + ["col"]).agg(pl.col("v").last(), pl.len().alias("n")).collect().pivot(
            on="col", index=keys, values=["v", "n"], aggregate_function="first"
        ).lazy()

    if num.select(pl.len()).collect().item() == 0:
        return finish(_empty())
    n_wide = wide(num)
    t_wide = wide(txt)
    n_wide = n_wide.rename({c: c[2:] for c in n_wide.collect_schema().names() if c.startswith("v_")})
    n_cols = n_wide.collect_schema().names()
    dup_cols = [c for c in n_cols if c.startswith("n_")]
    repeat = pl.max_horizontal(*[pl.col(c).fill_null(1) for c in dup_cols]) if dup_cols else pl.lit(1)  # empty file: no loan rows
    n_wide = n_wide.with_columns(repeat.alias("max_repeat")).drop(dup_cols)
    t_wide = t_wide.rename({c: c[2:] for c in t_wide.collect_schema().names() if c.startswith("v_")})
    if "maturity" not in t_wide.collect_schema().names():  # no maturity dates tagged in this file
        t_wide = t_wide.with_columns(pl.lit(None, dtype=pl.Date).alias("maturity"))
    t_wide = t_wide.select(keys + ["maturity"])

    df = (
        n_wide.join(t_wide, on=keys, how="left")
        .join(sub, on="adsh", how="inner")
        .with_columns(
            pl.col("ddate").str.to_date("%Y%m%d"),
            facility_class(pl.col("ident")).alias("facility_class"),
        )
        .collect()
    )
    for col in NUM_TAGS.values():  # a column absent from a release stays present as null
        if col not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    return finish(df)


def reported_totals(extracted: Path) -> pl.DataFrame:
    """Undimensioned InvestmentOwnedAtFairValue per (filing, date): what the filer says the whole portfolio is worth."""
    return (
        pl.scan_csv(extracted / "num.tsv", **_READ)
        .filter((pl.col("tag") == "InvestmentOwnedAtFairValue") & (pl.col("dimn") == "0") & (pl.col("qtrs") == "0"))
        .select("adsh", pl.col("ddate").str.to_date("%Y%m%d"), pl.col("value").cast(pl.Float64, strict=False).alias("reported_fv"))
        .unique(["adsh", "ddate"])
        .collect()
    )
