"""Which listed lenders' discounts are not explained by their loans, and does that predict returns?

SPECIFICATION R2, fixed before any R2 return was computed. R1 asked the same question with daily closes from a market-data
vendor, whose terms do not allow keeping them. It failed, with the wrong sign, and that was known when R2 was written. R2
repeats the rule on prices the funds report to the SEC. It is a re-run on public data, not a fresh test.

Formation    the quarter-end after book date t. A fund enters only if its filing for t was public before that day.
Signal       minus the residual of log(price / NAV per share) on five book measures, cross-section by cross-section:
             share of senior loans marked under 90, share with PIK, loan value / cost, log(assets / NAV), log(NAV).
             Price at formation, NAV at t. A high signal means a discount deeper than the book explains.
Benchmark    minus log(price / NAV per share): the plain discount. The residual must beat this to be worth having.
Return       price change plus distributions declared, from formation to the next quarter-end.
Universe     exchange-listed on the cover page of the filing itself, usable balance sheet, 20+ senior loan rows adding to
             30-110% of investments (above that the filing repeats loans or lists subtotals), market value of $200m+ at formation.
Judged on    mean rank correlation (IC) across dates, with a t-interval over dates. Secondary: top-third minus bottom-third
             return after costs (25bp a trade on each side, 2% a year to borrow the short side).
Reserved     no return is computed for t from 2026-03-31.

Changed from R1, all forced by the source: formation is about 15 days later (quarter-end prices only); a size floor stands in
for a trading-volume floor; funds that have since merged or delisted are now included.

Known before running: so few dates and funds cannot detect a small effect (see `power`). A fund that is acquired mid-quarter
files no closing price, so its last return is missing. Two signals are tried; both are reported.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import positions as P

COVERAGE = (0.3, 1.1)
MIN_LOANS, MIN_VALUE, MIN_FUNDS = 20, 2e8, 15
COST, BORROW = 0.0025, 0.02
LAST_RETURN_START = date(2025, 12, 31)
BOOK = ["under90", "pik_share", "loan_mark", "log_lev", "log_nav"]
SIGNALS = ["residual", "discount"]


def panel(funds: pl.DataFrame, quality: pl.DataFrame, prices: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    """One row per fund and quarter-end with the price known at formation. Contains no returns."""
    form = P.qend(pl.col("ddate"), 1)
    d = funds.filter("usable").join(quality, on=["cik", "ddate"]).filter((pl.col("loans") >= MIN_LOANS) & (pl.col("loan_fv") / pl.col("investments")).is_between(*COVERAGE))
    d = d.with_columns(form.alias("form")).filter(pl.max_horizontal("filed", "loans_filed") < pl.col("form"))
    at = prices.select("cik", "ddate", "price")
    d = (d.join(at.rename({"ddate": "form", "price": "price_form"}), on=["cik", "form"]).join(at.rename({"price": "price_book"}), on=["cik", "ddate"], how="left")
         .join(splits.rename({"ddate": "form"}), on=["cik", "form"], how="anti"))
    out = d.select("cik", "ddate", "form", (pl.col("price_form") / pl.col("navps")).log().alias("log_prem"), (pl.col("price_book") / pl.col("navps")).log().alias("log_prem_book"),
                   (pl.col("price_form") * pl.col("nav") / pl.col("navps")).alias("value"), "under90", "pik_share", "loan_mark",
                   (pl.col("assets") / pl.col("nav")).log().alias("log_lev"), pl.col("nav").log().alias("log_nav"))
    out = out.filter(pl.col("value") >= MIN_VALUE).sort("ddate", "cik")
    return out.filter(pl.len().over("ddate") >= MIN_FUNDS)


def add_signals(d: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for (_,), g in d.group_by(["ddate"], maintain_order=True):
        x = g.select(BOOK).to_numpy()
        lo, hi = np.quantile(x, [0.05, 0.95], axis=0)
        x = np.clip(x, lo, hi)
        sd = x.std(0)
        x = np.column_stack([np.ones(len(x)), (x - x.mean(0)) / np.where(sd > 0, sd, 1)])
        y = g["log_prem"].to_numpy()
        res = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        n, k = x.shape
        r2 = 1 - res.var() / y.var()
        parts.append(g.with_columns(pl.Series("residual", -res), (-pl.col("log_prem")).alias("discount"), pl.lit(1 - (1 - r2) * (n - 1) / (n - k)).alias("adj_r2")))
    return pl.concat(parts)


def add_returns(d: pl.DataFrame, prices: pl.DataFrame, paid: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    """Formation to the next quarter-end. Rows with no closing price, distribution figure or comparable share are dropped."""
    d = d.filter(pl.col("ddate") <= LAST_RETURN_START).with_columns(P.qend(pl.col("form"), 1).alias("end"))
    p = prices.select("cik", "ddate", "price")
    return (d.join(p.rename({"ddate": "form", "price": "_a"}), on=["cik", "form"]).join(p.rename({"ddate": "end", "price": "_b"}), on=["cik", "end"])
            .join(paid.rename({"ddate": "end"}), on=["cik", "end"]).join(splits.rename({"ddate": "end"}), on=["cik", "end"], how="anti")
            .with_columns(((pl.col("_b") + pl.col("paid")) / pl.col("_a") - 1).alias("ret")).drop("_a", "_b", "paid", "end").sort("ddate", "cik"))


def ic(d: pl.DataFrame, s: str) -> np.ndarray:
    return np.array([np.corrcoef(g[s].rank().to_numpy(), g["ret"].rank().to_numpy())[0, 1] for _, g in d.group_by("ddate", maintain_order=True)])


def power(n_by_date: list[int], draws: int = 20000, seed: int = 11) -> dict:
    """Smallest true mean IC found with 80% power by a two-sided 5% t-test, if dates are independent."""
    rng = np.random.default_rng(seed)
    n, k = np.array(n_by_date), len(n_by_date)
    noise = rng.normal(size=(draws, k)) / np.sqrt(n - 1)
    crit = T95[k - 1]
    for m in np.arange(0.01, 0.6, 0.005):
        x = m + noise
        if (np.abs(x.mean(1) / (x.std(1, ddof=1) / np.sqrt(k))) > crit).mean() >= 0.8:
            return {"dates": k, "median_funds": float(np.median(n)), "min_detectable_ic": float(round(m, 3))}
    raise RuntimeError("no detectable effect in range")


T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120}


def interval(x: np.ndarray) -> list[float]:
    half = T95[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean() - half), float(x.mean() + half)]


def long_short(d: pl.DataFrame, s: str) -> np.ndarray:
    """Equal-weight top third minus bottom third per period, after costs on actual turnover and borrow."""
    out, prev = [], {}
    for _, g in d.group_by("ddate", maintain_order=True):
        g = g.sort(s, "cik")
        k = g.height // 3
        w = {c: -1 / k for c in g["cik"][:k]} | {c: 1 / k for c in g["cik"][-k:]}
        r = dict(g.select("cik", "ret").iter_rows())
        turn = sum(abs(w.get(c, 0) - prev.get(c, 0)) for c in {*w, *prev})
        out.append(sum(v * r[c] for c, v in w.items()) - COST * turn - BORROW / 4)
        prev = w
    return np.array(out)


def evaluate(d: pl.DataFrame) -> dict:
    out = {"fund_quarters": d.height, "dates": d["ddate"].n_unique(), "signals": {}}
    x = {s: ic(d, s) for s in SIGNALS}
    for s in SIGNALS:
        ls = long_short(d, s)
        out["signals"][s] = {"mean_ic": float(x[s].mean()), "ic_ci95": interval(x[s]), "dates_positive": int((x[s] > 0).sum()),
                             "ls_net_per_quarter": float(ls.mean()), "ls_ci95": interval(ls), "ls_worst_quarter": float(ls.min()), "ls_by_date": [float(v) for v in ls]}
    diff = x["residual"] - x["discount"]
    out["residual_minus_discount_ic"] = {"mean": float(diff.mean()), "ci95": interval(diff)}
    return out
