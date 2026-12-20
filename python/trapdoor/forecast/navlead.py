"""Does the stock market's discount come before the fund's own write-down?

SPECIFICATION N2, fixed before any N2 result was computed. N1 asked this with vendor prices read 75 days after quarter-end
and found a partial rank correlation of about -0.3 on many of the same funds and dates. N2 repeats it on prices the funds
report to the SEC, so it checks that N1 survives a free source and a wider universe. It is not a fresh test.

Sample       the R2 panel (relval.py), including funds that have since merged or delisted.
Outcome      log change in NAV per share from book date t to the next quarter-end. A change outside the split band is dropped.
Signal       minus log(price / NAV per share), BOTH AT t. The price is struck before any of the outcome quarter happens.
             Expected sign: deeper discount, larger NAV fall.
Primary      mean rank correlation across dates after removing, by rank regression at each date, what the fund already
             reported: its previous quarter's NAV change, share of loans marked under 90, and loan value / cost.
Secondary    the same with the price one quarter-end later (closest to N1, which read it after most of the quarter had
             passed); the raw rank correlation; the raw one at four quarters (windows overlap, so no interval is given).
Known        NAV also falls when a fund pays out more than it earns.
"""

from __future__ import annotations

from datetime import date
from functools import cache

import numpy as np
import polars as pl

from . import positions as P
from .relval import MIN_VALUE, interval
from .secprice import SPLIT

CONTROLS = ["nav_prev", "under90", "loan_mark"]
LAST_OUTCOME = date(2026, 6, 30)
MIN_AT_DATE = 12


def attach(d: pl.DataFrame, funds: pl.DataFrame) -> pl.DataFrame:
    nav = _navs(funds.filter(pl.col("ddate") <= LAST_OUTCOME))
    rows = d.select("cik", "ddate").rows()
    col = lambda a, b: pl.Series([_change(nav, c, _q(t, a), _q(t, b)) for c, t in rows], dtype=pl.Float64)
    return d.with_columns(col(-1, 0).alias("nav_prev"), col(0, 1).alias("nav_1"), col(1, 2).alias("nav_2nd"), col(-3, 0).alias("nav_prev3"), col(0, 4).alias("nav_4"),
                          (-pl.col("log_prem_book")).alias("discount"), (-pl.col("log_prem")).alias("discount_late"))


def _rank(x: np.ndarray) -> np.ndarray:
    r = pl.Series(x).rank().to_numpy()
    return (r - r.mean()) / r.std()


def partial_ic(g: pl.DataFrame, y: str, controls: list[str], x: str = "discount") -> float:
    z = np.column_stack([np.ones(g.height), *[_rank(g[c].to_numpy()) for c in controls]])
    a, b = (_rank(v) - z @ np.linalg.lstsq(z, _rank(v), rcond=None)[0] for v in (g[x].to_numpy(), g[y].to_numpy()))
    return float(np.corrcoef(a, b)[0, 1])


def run(d: pl.DataFrame, y: str, controls: list[str], x: str = "discount") -> tuple[pl.DataFrame, np.ndarray]:
    d = d.drop_nulls([x, y, *controls]).sort("ddate", "cik").filter(pl.len().over("ddate") >= MIN_AT_DATE)
    return d, np.array([partial_ic(g, y, controls, x) for _, g in d.group_by("ddate", maintain_order=True)])


def summary(d: pl.DataFrame, y: str, controls: list[str], x: str = "discount") -> dict:
    s, v = run(d, y, controls, x)
    return {"n": s.height, "dates": len(v), "ic": float(v.mean()), "ci95": interval(v), "dates_negative": int((v < 0).sum())}


def evaluate(d: pl.DataFrame) -> dict:
    x, main = run(d, "nav_1", CONTROLS)
    x4, raw4 = run(d, "nav_4", [])
    thirds = x.with_columns(((pl.col("discount").rank("ordinal").over("ddate") - 1) * 3 // pl.len().over("ddate")).alias("k")).group_by("k").agg(pl.col("nav_1").mean()).sort("k")
    return {"fund_quarters": x.height, "funds": x["cik"].n_unique(), "primary": summary(d, "nav_1", CONTROLS), "primary_by_date": [float(v) for v in main],
            "late_price": summary(d, "nav_1", CONTROLS, "discount_late"), "raw": summary(d, "nav_1", []),
            "raw_ic_4q": float(raw4.mean()), "dates_4q": len(raw4), "fund_quarters_4q": x4.height, "nav_change_by_third_small_to_deep_discount": thirds["nav_1"].to_list()}


def robustness(d: pl.DataFrame) -> dict:
    """The checks N1 added after its primary result, listed here in advance."""
    long = [*CONTROLS, "nav_prev3"]
    drop = [summary(d.filter(pl.col("cik") != c), "nav_1", CONTROLS)["ic"] for c in d["cik"].unique().sort()]
    return {"three_quarter_history": summary(d, "nav_1", long), "leverage_and_size": summary(d, "nav_1", [*CONTROLS, "log_lev", "log_nav"]),
            "second_quarter": summary(d, "nav_2nd", CONTROLS), "second_quarter_three_quarter_history": summary(d, "nav_2nd", long),
            "below_nav_only": summary(d.filter(pl.col("discount") > 0), "nav_1", CONTROLS),
            "raw_own_three_quarter_history": summary(d.with_columns((-pl.col("nav_prev3")).alias("own")), "nav_1", [], "own"),
            "drop_one_fund_ic": [min(drop), max(drop)]}


def _change(nav: dict, cik: int, a: date, b: date) -> float | None:
    """Log change. None if it is too large to be anything but a share split."""
    x, y = nav.get((cik, a)), nav.get((cik, b))
    if x is None or y is None or not SPLIT[0] < y / x < SPLIT[1]:
        return None
    return float(np.log(y / x))


def _navs(funds: pl.DataFrame) -> dict:
    return {(c, t): v for c, t, v in funds.filter(pl.col("navps") > 0).select("cik", "ddate", "navps").iter_rows()}


@cache
def _q(t: date, k: int) -> date:
    return pl.DataFrame({"t": [t]}).select(P.qend(pl.col("t"), k))["t"][0]


def signals(funds: pl.DataFrame, prices: pl.DataFrame, tickers: pl.DataFrame, asof: date) -> pl.DataFrame:
    """What a frozen fund ranking uses: price and NAV at `asof`, both as filed. `funds` and `prices` must hold nothing filed later than the freeze."""
    nav = _navs(funds)
    d = funds.filter((pl.col("ddate") == asof) & pl.col("usable")).join(prices.select("cik", "ddate", "price"), on=["cik", "ddate"]).filter(
        pl.col("price") * pl.col("nav") / pl.col("navps") >= MIN_VALUE).join(tickers, on="cik").sort("cik")
    return d.select("cik", "ticker", (pl.col("price") / pl.col("navps")).log().alias("log_prem")).with_columns(
        pl.Series("nav_prev", [_change(nav, c, _q(asof, -1), asof) for c in d["cik"]], dtype=pl.Float64), pl.Series("nav_prev3", [_change(nav, c, _q(asof, -3), asof) for c in d["cik"]], dtype=pl.Float64))


def next_change(funds: pl.DataFrame, ranks: pl.DataFrame, asof: date) -> pl.DataFrame:
    nav = _navs(funds)
    return pl.DataFrame({"cik": ranks["cik"], "nav_change": [_change(nav, c, asof, _q(asof, 1)) for c in ranks["cik"]]}, schema_overrides={"nav_change": pl.Float64})
