"""Loss forecast from each fund's own loans, beside the loss its share price implies.

The forecast covers one year. The implied figure is every future loss the discount would have to stand for, so the
two are not like for like; `breakeven_share` asks what part of the book would have to be cut for the price to be right.
Share prices are the funds' own, from the same filings (secprice.py).
"""

from __future__ import annotations

from datetime import date

import polars as pl

from ..marks import match
from . import freeze, positions as P

H = 4
THIN = 0.25   # below this share of investments matched as senior loans, a fund's forecast says little
K = ["cik", "borrower", "ddate"]


def later_values(starts: pl.DataFrame, values: pl.DataFrame) -> pl.DataFrame:
    """Value / cost of each starting loan at every later quarter-end within a year where it still appears."""
    out = [starts.with_columns(P.qend(pl.col("ddate"), j).alias("t"), pl.lit(j).alias("j"))
           .join(values.select("cik", "borrower", pl.col("ddate").alias("t"), pl.col("fc").alias("fc_later")), on=["cik", "borrower", "t"])
           for j in range(1, H + 1)]
    return pl.concat(out)


def severity(events: pl.DataFrame, values: pl.DataFrame) -> float:
    """Value-weighted fall, at its worst quarter-end, of loans that were marked down. A fraction of cost."""
    w = later_values(events, values).group_by(K).agg(((pl.col("fc") - pl.col("fc_later")).max() / 100).alias("loss"), pl.col("fv").first())
    return (w["loss"] * w["fv"]).sum() / w["fv"].sum()


def further_loss(low: pl.DataFrame, values: pl.DataFrame) -> float:
    """For loans already below 95: value-weighted fall over the next year, to the last value seen. Gone at once counts as 0."""
    last = later_values(low, values).sort("j").group_by(K).agg(((pl.col("fc") - pl.col("fc_later")) / pl.col("fc")).last().alias("loss"))
    x = low.join(last, on=K, how="left").with_columns(pl.col("loss").fill_null(0))
    return (x["loss"] * x["fv"]).sum() / x["fv"].sum()


def fund_table(loans: pl.DataFrame, implied: pl.DataFrame, sev: float, low_loss: float) -> pl.DataFrame:
    """`loans`: cik, fv, px, p (chance of a markdown; used only for loans at 95+). One row per fund with loans.

    The rate found on the matched senior loans is applied to the whole investment book."""
    near = pl.col("px") >= P.AT_RISK
    g = loans.group_by("cik").agg(
        pl.col("fv").sum().alias("loan_fv"), (pl.col("fv").filter(~near).sum() / pl.col("fv").sum()).alias("low_share"),
        ((pl.col("p") * pl.col("fv")).filter(near).sum() / pl.col("fv").filter(near).sum()).fill_nan(0).alias("markdown_p"))
    return (implied.join(g, on="cik")
            .with_columns((pl.col("loan_fv") / pl.col("investments")).alias("coverage"),
                          (pl.col("loan_fv") / pl.col("investments") < THIN).alias("thin"),
                          ((1 - pl.col("low_share")) * pl.col("markdown_p") * sev + pl.col("low_share") * low_loss).alias("forecast_loss"),
                          (pl.col("implied_loss") / sev).alias("breakeven_share"))
            .sort("implied_loss", descending=True))


def compute(panel: pl.DataFrame, quality: pl.DataFrame, implied: pl.DataFrame, asof: date) -> tuple[pl.DataFrame, dict]:
    """Past losses come from windows closed by `LAST_OPEN_DATE`, the same limit the forecast trains under."""
    d = P.link(P.schedules(panel, quality, min(asof, P.LAST_OPEN_DATE)))
    values = P.price(d, P.OUTCOME_BAND, need_rate=False)
    train = freeze.training(panel, quality, asof, H)
    sev = severity(train.filter("y"), values)
    past = P.price(d, match.PAR_COST_BAND, need_rate=True)
    low_past = past.filter((pl.col("px") < P.AT_RISK) & (P.qend(pl.col("ddate"), H) <= min(asof, P.LAST_OPEN_DATE)))
    low_loss = further_loss(low_past, values)

    now = P.price(P.link(P.schedules(panel, quality, asof)), match.PAR_COST_BAND, need_rate=True).filter(pl.col("ddate") == asof)
    p, meta = freeze.forecast(panel, quality, asof, horizons=(H,))
    loans = now.join(p.select("cik", "borrower", pl.col(f"p_markdown_{H}q").alias("p")), on=["cik", "borrower"], how="left")
    table = fund_table(loans, implied, sev, low_loss)
    realised = past.filter(P.qend(pl.col("ddate"), H) <= min(asof, P.LAST_OPEN_DATE))
    by_start = {str(t): further_loss(realised.filter(pl.col("ddate") == t), values) for t in realised["ddate"].unique().sort()}
    return table, {"realised_1y_all": further_loss(realised, values), "realised_1y_by_start": by_start, "asof": str(asof), "severity": sev, "further_loss_below_95": low_loss, "events": int(train["y"].sum()), "below_95_history": low_past.height}
