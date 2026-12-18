"""Does the stock market's discount come before the fund's own write-down?

SPECIFICATION N1, fixed before any NAV change was compared with a discount. It was written after R1 found that deep
discounts were followed by poor returns, on the same funds and dates, so it explains that result and does not confirm it.

Sample       the R1 panel: same funds, dates and formation rule (quarter-end t + 75 days, filing for t already public).
Outcome      log change in NAV per share from t to the next quarter-end, restated for splits. Reported after formation.
Signal       minus log(price / NAV per share) at formation. Expected sign: deeper discount, larger NAV fall.
Primary      mean rank correlation across dates after removing, by rank regression at each date, what the fund already
             reported: its previous quarter's NAV change, share of loans marked under 90, and loan value / cost.
Secondary    the raw rank correlation, and the raw one at four quarters (windows overlap, so no interval is given).
Known        NAV also falls when a fund pays out more than it earns. Formation is about 15 days before the next quarter-end,
             so part of the NAV change has already happened, unreported, when the price is read.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import positions as P
from .relval import MIN_ADV, interval, split_factor

CONTROLS = ["nav_prev", "under90", "loan_mark"]
LAST_OUTCOME = date(2026, 6, 30)


def attach(d: pl.DataFrame, funds: pl.DataFrame, prices: dict[str, pl.DataFrame]) -> pl.DataFrame:
    nav = {(c, t): v for c, t, v in funds.filter((pl.col("navps") > 0) & (pl.col("ddate") <= LAST_OUTCOME)).select("cik", "ddate", "navps").iter_rows()}
    q = d.with_columns(P.qend(pl.col("ddate"), -1).alias("p1"), P.qend(pl.col("ddate"), 1).alias("n1"), P.qend(pl.col("ddate"), 2).alias("n2"), P.qend(pl.col("ddate"), -3).alias("p3"), P.qend(pl.col("ddate"), 4).alias("n4"))

    def change(r, a, b):
        x, y = nav.get((r["cik"], r[a])), nav.get((r["cik"], r[b]))
        return None if x is None or y is None else float(np.log(y / (x * split_factor(prices[r["ticker"]], r[a], r[b]))))
    rows = q.to_dicts()
    return d.with_columns(pl.Series("nav_prev", [change(r, "p1", "ddate") for r in rows], dtype=pl.Float64), pl.Series("nav_1", [change(r, "ddate", "n1") for r in rows], dtype=pl.Float64),
                          pl.Series("nav_2nd", [change(r, "n1", "n2") for r in rows], dtype=pl.Float64), pl.Series("nav_prev3", [change(r, "p3", "ddate") for r in rows], dtype=pl.Float64),
                          pl.Series("nav_4", [change(r, "ddate", "n4") for r in rows], dtype=pl.Float64))


def _rank(x: np.ndarray) -> np.ndarray:
    r = pl.Series(x).rank().to_numpy()
    return (r - r.mean()) / r.std()


def partial_ic(g: pl.DataFrame, y: str, controls: list[str]) -> float:
    z = np.column_stack([np.ones(g.height), *[_rank(g[c].to_numpy()) for c in controls]])
    a, b = (_rank(v) - z @ np.linalg.lstsq(z, _rank(v), rcond=None)[0] for v in (g["discount"].to_numpy(), g[y].to_numpy()))
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(d: pl.DataFrame) -> dict:
    def run(y, controls):
        x = d.drop_nulls([y, *controls])
        return x, np.array([partial_ic(g, y, controls) for _, g in x.sort("ddate", "cik").group_by("ddate", maintain_order=True)])
    x, main = run("nav_1", CONTROLS)
    _, raw = run("nav_1", [])
    x4, raw4 = run("nav_4", [])
    thirds = x.with_columns(((pl.col("discount").rank("ordinal").over("ddate") - 1) * 3 // pl.len().over("ddate")).alias("k")).group_by("k").agg(pl.col("nav_1").mean()).sort("k")
    return {"fund_quarters": x.height, "dates": len(main), "partial_ic": float(main.mean()), "partial_ci95": interval(main), "partial_by_date": [float(v) for v in main],
            "raw_ic": float(raw.mean()), "raw_ci95": interval(raw), "raw_ic_4q": float(raw4.mean()), "dates_4q": len(raw4), "fund_quarters_4q": x4.height,
            "nav_change_by_third_small_to_deep_discount": thirds["nav_1"].to_list()}


def robustness(d: pl.DataFrame) -> dict:
    """Added after the primary result was seen. `second_quarter` uses only NAV changes that begin after the price is read."""
    def run(x, y, controls):
        x = x.drop_nulls([y, *controls])
        v = np.array([partial_ic(g, y, controls) for _, g in x.sort("ddate", "cik").group_by("ddate", maintain_order=True) if g.height >= 12])
        return {"n": x.height, "dates": len(v), "ic": float(v.mean()), "ci95": interval(v), "dates_negative": int((v < 0).sum())}
    long = [*CONTROLS, "nav_prev3"]
    drop = [run(d.filter(pl.col("cik") != c), "nav_1", CONTROLS)["ic"] for c in d["cik"].unique().sort()]
    return {"three_quarter_history": run(d, "nav_1", long), "leverage_and_size": run(d, "nav_1", [*CONTROLS, "log_lev", "log_nav"]),
            "second_quarter": run(d, "nav_2nd", CONTROLS), "second_quarter_three_quarter_history": run(d, "nav_2nd", long),
            "below_nav_only": run(d.filter(pl.col("log_prem") < 0), "nav_1", CONTROLS),
            "raw_discount": run(d, "nav_1", []), "raw_own_three_quarter_history": run(d.with_columns((-pl.col("nav_prev3")).alias("discount")), "nav_1", []),
            "drop_one_fund_ic": [min(drop), max(drop)], "funds": d["cik"].n_unique()}


def _change(nav: dict, cik: int, p: pl.DataFrame, a: date, b: date) -> float | None:
    x, y = nav.get((cik, a)), nav.get((cik, b))
    return None if x is None or y is None else float(np.log(y / (x * split_factor(p, a, b))))


def _navs(funds: pl.DataFrame) -> dict:
    return {(c, t): v for c, t, v in funds.filter(pl.col("navps") > 0).select("cik", "ddate", "navps").iter_rows()}


def _q(t: date, k: int) -> date:
    return pl.DataFrame({"t": [t]}).select(P.qend(pl.col("t"), k))["t"][0]


def signals(funds: pl.DataFrame, tickers: pl.DataFrame, prices: dict[str, pl.DataFrame], asof: date, price_date: date) -> pl.DataFrame:
    """What a frozen fund ranking uses. `funds` must hold nothing filed after `price_date`."""
    nav, rows = _navs(funds), []
    ok = set(funds.filter((pl.col("ddate") == asof) & pl.col("usable"))["cik"])
    for cik, t in tickers.sort("cik").iter_rows():
        p = prices[t].filter(pl.col("date") <= price_date)
        if cik not in ok or not p.height or p["date"][-1] != price_date or (p["close"] * p["volume"]).tail(60).mean() < MIN_ADV:
            continue
        rows.append((cik, t, float(np.log(p["close"][-1] / (nav[cik, asof] * split_factor(p, asof, price_date)))), _change(nav, cik, p, _q(asof, -1), asof), _change(nav, cik, p, _q(asof, -3), asof)))
    return pl.DataFrame(rows, schema={"cik": pl.Int64, "ticker": pl.String, "log_prem": pl.Float64, "nav_prev": pl.Float64, "nav_prev3": pl.Float64}, orient="row")


def next_change(funds: pl.DataFrame, ranks: pl.DataFrame, prices: dict[str, pl.DataFrame], asof: date) -> pl.DataFrame:
    nav = _navs(funds)
    return pl.DataFrame({"cik": ranks["cik"], "nav_change": [_change(nav, c, prices[t], asof, _q(asof, 1)) for c, t in ranks.select("cik", "ticker").iter_rows()]}, schema_overrides={"nav_change": pl.Float64})
