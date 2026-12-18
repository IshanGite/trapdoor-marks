"""Which listed lenders' discounts are not explained by their loans, and does that predict returns?

SPECIFICATION R1, fixed before any stock return was computed.

Formation    quarter-end t + 75 days, first trading day. A fund enters only if its filing for t was public the day before.
Signal       minus the residual of log(price / NAV per share) on five book measures, cross-section by cross-section:
             share of senior loans marked under 90, share with PIK, loan value / cost, log(assets / NAV), log(NAV).
             A high signal means a discount deeper than the book explains.
Benchmark    minus log(price / NAV per share): the plain discount. The residual must beat this to be worth having.
Return       total return to the next formation date.
Universe     usable balance sheet, 20+ senior loan rows adding to 30-110% of investments (above that the filing repeats
             loans or lists subtotals), 60-day average trading of $2m+ a day at formation.
Judged on    mean rank correlation (IC) across dates, with a t-interval over dates. Secondary: top-third minus bottom-third
             return after costs (25bp a trade on each side, 2% a year to borrow the short side).
Reserved     no return is computed for t from 2026-03-31.

Known before running: so few dates and funds cannot detect a small effect (see `power`). Only funds listed today with
a price history are included, so merged and delisted funds are missing. Two signals are tried; both are reported.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

from . import positions as P

COVERAGE = (0.3, 1.1)
LAG_DAYS, MIN_LOANS, MIN_ADV, MIN_FUNDS = 75, 20, 2e6, 15
COST, BORROW = 0.0025, 0.02
LAST_RETURN_START = date(2025, 12, 31)
BOOK = ["under90", "pik_share", "loan_mark", "log_lev", "log_nav"]
SIGNALS = ["residual", "discount"]


def formation(t: date, days: list[date]) -> date | None:
    target = t + timedelta(days=LAG_DAYS)
    return next((d for d in days if d >= target), None)


def split_factor(p: pl.DataFrame, after: date, to: date) -> float:
    """Price change from splits and spin-offs after `after` up to `to`: NAV per share is stated before them, the price after."""
    d = p.sort("date").with_columns((pl.col("close") / pl.col("close").shift() / (pl.col("adjClose") / pl.col("adjClose").shift())).alias("j"))
    j = d.filter((pl.col("date") > after) & (pl.col("date") <= to) & ((pl.col("j") - 1).abs() > 0.2))["j"]
    return float(np.prod(j.to_numpy())) if len(j) else 1.0


def panel(funds: pl.DataFrame, quality: pl.DataFrame, tickers: pl.DataFrame, prices: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """One row per fund and quarter-end with the price known at formation. Contains no returns."""
    days = sorted(set().union(*[set(p["date"]) for p in prices.values()]))
    d = funds.filter("usable").join(quality, on=["cik", "ddate"]).join(tickers, on="cik").filter((pl.col("loans") >= MIN_LOANS) & (pl.col("loan_fv") / pl.col("investments")).is_between(*COVERAGE))
    rows = []
    for r in d.iter_rows(named=True):
        f = formation(r["ddate"], days)
        if f is None or max(r["filed"], r["loans_filed"]) >= f:
            continue
        p = prices[r["ticker"]].filter(pl.col("date") <= f)
        if not p.height or p["date"][-1] != f:
            continue
        adv = float((p["close"] * p["volume"]).tail(60).mean())
        rows.append({"cik": r["cik"], "ticker": r["ticker"], "ddate": r["ddate"], "form": f, "log_prem": float(np.log(p["close"][-1] / (r["navps"] * split_factor(p, r["ddate"], f)))), "adv": adv,
                     "under90": r["under90"], "pik_share": r["pik_share"], "loan_mark": r["loan_mark"], "log_lev": float(np.log(r["assets"] / r["nav"])), "log_nav": float(np.log(r["nav"]))})
    out = pl.DataFrame(rows).filter(pl.col("adv") >= MIN_ADV).sort("ddate", "cik")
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


def add_returns(d: pl.DataFrame, prices: dict[str, pl.DataFrame]) -> pl.DataFrame:
    d = d.filter(pl.col("ddate") <= LAST_RETURN_START)
    days = sorted(set().union(*[set(p["date"]) for p in prices.values()]))
    out = []
    for r in d.iter_rows(named=True):
        end = formation(_next_quarter_end(r["ddate"]), days)
        p = prices[r["ticker"]]
        a, b = p.filter(pl.col("date") == r["form"])["adjClose"], p.filter(pl.col("date") <= end)["adjClose"]
        out.append(float(b[-1] / a[0] - 1))
    return d.with_columns(pl.Series("ret", out))


def _next_quarter_end(t: date) -> date:
    return pl.DataFrame({"x": [t]}).select(P.qend(pl.col("x"), 1))["x"][0]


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
