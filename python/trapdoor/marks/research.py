"""Questions MARKS can answer with public data, each with a pre-stated test and an either-way reading.

Input: manager_prices.parquet (one pooled senior-debt price per manager x borrower x quarter-end).
All statistics are in Polars (no numpy in the research venv). Uncertainty: standard errors clustered by
BORROWER, because one borrower's marks are correlated across managers and quarters; bootstrap draws resample
borrowers, not rows.

Q1  House style. Does a manager mark systematically above or below co-lenders on the SAME borrower and date?
    deviation = own price - mean of the other managers' prices (leave-one-out). Manager effect = mean deviation.
    Persistence check: correlate effects estimated on 2021-2023 vs 2024-2026. A real house style persists;
    noise does not.
Q2  Who moves? When two managers disagree, does the higher mark come down to the lower one, or the lower go up?
    Market-adjusted next-quarter change of each side, as a share of the gap. If high marks fall toward low marks
    more than the reverse, the conservative mark leads (bad news is priced first by the lowest marker).
Q3  Is disagreement informative? Does cross-manager range at t predict a large markdown (consensus falls >= 5 pts
    within the next 4 quarters)? AUC of range_t, overall and among loans still marked >= 95, where the price
    level itself carries little signal.
Q4  Stale marks. How often does a manager leave a mark unchanged while every co-lender moves by > 2 pts?
"""

from __future__ import annotations

import math

import polars as pl

QUARTER_END = (pl.col("ddate").dt.month().is_in([3, 6, 9, 12])) & (pl.col("ddate") == pl.col("ddate").dt.month_end())
_G = ["ddate", "key"]


def quarterly(prices: pl.DataFrame) -> pl.DataFrame:
    p = prices.filter(QUARTER_END).select("ddate", "key", "manager", "price", "par")
    return p.with_columns(pl.col("ddate").dt.offset_by("3mo").dt.month_end().alias("next"))


def with_peers(p: pl.DataFrame) -> pl.DataFrame:
    """Add leave-one-out peer mean and deviation; keep borrower-dates with >= 2 managers."""
    n = pl.len().over(_G)
    s = pl.col("price").sum().over(_G)
    return (p.with_columns(n.alias("n_mgr"))
            .filter(pl.col("n_mgr") >= 2)
            .with_columns(((s - pl.col("price")) / (pl.col("n_mgr") - 1)).alias("peer"))
            .with_columns((pl.col("price") - pl.col("peer")).alias("dev")))


def _clustered_mean(df: pl.DataFrame, by: str, val: str, cluster: str = "key") -> pl.DataFrame:
    """Mean of `val` per `by`, with a cluster-robust SE (clusters = borrowers)."""
    m = df.group_by(by).agg(pl.col(val).mean().alias("mean"), pl.len().alias("n"), pl.col(cluster).n_unique().alias("borrowers"))
    e = df.join(m.select(by, "mean"), on=by).with_columns((pl.col(val) - pl.col("mean")).alias("_e"))
    c = e.group_by([by, cluster]).agg(pl.col("_e").sum().alias("_s")).group_by(by).agg(
        (pl.col("_s") ** 2).sum().alias("_ss"), pl.len().alias("_G"))
    return (m.join(c, on=by).with_columns(
        # small-sample correction G/(G-1)
        ((pl.col("_ss") * pl.col("_G") / (pl.col("_G") - 1)).sqrt() / pl.col("n")).alias("se"))
        .drop("_ss", "_G").with_columns((pl.col("mean") / pl.col("se")).alias("t")))


def house_style(p: pl.DataFrame, min_obs: int = 150, split: str = "2024-01-01") -> tuple[pl.DataFrame, dict]:
    d = with_peers(p)
    eff = _clustered_mean(d, "manager", "dev").filter(pl.col("n") >= min_obs).sort("mean")
    cut = pl.lit(split).str.to_date()
    a = _clustered_mean(d.filter(pl.col("ddate") < cut), "manager", "dev").filter(pl.col("n") >= min_obs // 3)
    b = _clustered_mean(d.filter(pl.col("ddate") >= cut), "manager", "dev").filter(pl.col("n") >= min_obs // 3)
    ab = a.select("manager", pl.col("mean").alias("early")).join(b.select("manager", pl.col("mean").alias("late")), on="manager")
    persist = {
        "managers_in_both_halves": ab.height,
        "pearson": _corr(ab, "early", "late"),
        "spearman": _corr(ab.with_columns(pl.col("early").rank(), pl.col("late").rank()), "early", "late"),
        "split": split,
    }
    return eff, persist


def _corr(df: pl.DataFrame, x: str, y: str) -> float | None:
    if df.height < 3:
        return None
    return df.select(pl.corr(x, y)).item()


def who_moves(p: pl.DataFrame, min_gap: float = 2.0) -> pl.DataFrame:
    """Pairs (lo, hi) on the same borrower at t, both still marking at t+1. Changes are market-adjusted by
    subtracting the quarter's mean change across all manager-borrower marks."""
    nxt = p.select(pl.col("ddate").alias("next"), "key", "manager", pl.col("price").alias("price_next"))
    moved = p.join(nxt, on=["next", "key", "manager"], how="inner").with_columns((pl.col("price_next") - pl.col("price")).alias("chg"))
    mkt = moved.group_by("ddate").agg(pl.col("chg").mean().alias("mkt"))
    moved = moved.join(mkt, on="ddate").with_columns((pl.col("chg") - pl.col("mkt")).alias("adj"))
    m = moved.select("ddate", "key", "manager", "price", "adj")
    pr = m.join(m, on=["ddate", "key"], suffix="_hi").filter(pl.col("price_hi") - pl.col("price") >= min_gap)
    pr = pr.with_columns((pl.col("price_hi") - pl.col("price")).alias("gap"))
    return pr.select("ddate", "key", pl.col("manager").alias("lo_mgr"), pl.col("manager_hi").alias("hi_mgr"), "gap",
                     pl.col("adj").alias("lo_move"), pl.col("adj_hi").alias("hi_move"))


def who_moves_summary(pairs: pl.DataFrame, draws: int = 400, seed: int = 1) -> dict:
    """Share of the gap closed by the high side falling vs the low side rising (ratio of sums), with a
    borrower-cluster bootstrap CI."""
    def stat(df: pl.DataFrame) -> tuple[float, float]:
        g = df["gap"].sum()
        return (-df["hi_move"].sum() / g, df["lo_move"].sum() / g)

    hi, lo = stat(pairs)
    keys = pairs.select("key").unique().sort("key")   # sorted: unique() order is not stable, so seeded draws would differ run to run
    by_key = pairs.group_by("key").agg(pl.col("gap").sum(), pl.col("hi_move").sum(), pl.col("lo_move").sum())
    diffs = []
    for i in range(draws):
        s = keys.sample(keys.height, with_replacement=True, seed=seed + i).join(by_key, on="key")
        h, l = stat(s)
        diffs.append(h - l)
    diffs.sort()
    return {"pairs": pairs.height, "borrowers": keys.height, "share_closed_by_high_falling": hi, "share_closed_by_low_rising": lo,
            "difference": hi - lo, "diff_ci95": [diffs[int(0.025 * draws)], diffs[int(0.975 * draws) - 1]]}


def auc(score: pl.Series, label: pl.Series) -> float | None:
    """Mann-Whitney AUC with average ranks for ties."""
    df = pl.DataFrame({"s": score, "y": label}).drop_nulls()
    n1 = int(df["y"].sum())
    n0 = df.height - n1
    if n1 == 0 or n0 == 0:
        return None
    r = df.with_columns(pl.col("s").rank("average").alias("r"))
    return (r.filter(pl.col("y"))["r"].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def markdown_events(prices: pl.DataFrame, drop: float = 5.0, horizon_q: int = 4) -> pl.DataFrame:
    """Borrower-dates with >= 2 managers, labelled 1 if the consensus (median manager price, any number of
    managers) falls by >= `drop` within `horizon_q` quarters. Dates without the full horizon observed are dropped."""
    p = quarterly(prices)
    cons = p.group_by(_G).agg(pl.col("price").median().alias("cons"))
    last = cons["ddate"].max()
    multi = with_peers(p).group_by(_G).agg(
        pl.col("price").max().sub(pl.col("price").min()).alias("range"), pl.col("price").median().alias("med"), pl.len().alias("n_mgr"))
    multi = multi.filter(pl.col("ddate").dt.offset_by(f"{3 * horizon_q}mo").dt.month_end() <= last)
    fut = (multi.select(_G).join(cons.rename({"ddate": "fdate", "cons": "fcons"}), on="key")
           .filter((pl.col("fdate") > pl.col("ddate")) & (pl.col("fdate") <= pl.col("ddate").dt.offset_by(f"{3 * horizon_q}mo").dt.month_end()))
           .group_by(_G).agg(pl.col("fcons").min().alias("fmin"), pl.len().alias("f_obs")))
    out = multi.join(fut, on=_G, how="left")
    return out.with_columns(((pl.col("med") - pl.col("fmin")) >= drop).fill_null(False).alias("event"),
                            pl.col("f_obs").fill_null(0))


def predictive(ev: pl.DataFrame, split: str = "2024-01-01") -> dict:
    """AUC of the range (and, as a benchmark, of 100 - median price) for future large markdowns. Reported
    overall, for loans still marked >= 95, and for the later half alone (no parameters are fitted, so 'later
    half' is a stability check, not an out-of-sample fit)."""
    seen = ev.filter(pl.col("f_obs") > 0)
    res = {}
    for name, sub in [("all", seen), ("marked_ge_95", seen.filter(pl.col("med") >= 95)),
                      ("from_" + split, seen.filter(pl.col("ddate") >= pl.lit(split).str.to_date()))]:
        res[name] = {"n": sub.height, "events": int(sub["event"].sum()), "base_rate": sub["event"].mean() if sub.height else None,
                     "auc_range": auc(sub["range"], sub["event"]), "auc_price_level": auc(100 - sub["med"], sub["event"])}
        hi = sub.filter(pl.col("range") > 5)
        res[name]["event_rate_if_range_gt5"] = hi["event"].mean() if hi.height else None
        res[name]["n_range_gt5"] = hi.height
    return res


def stale(p: pl.DataFrame, moved: float = 2.0, still: float = 0.01) -> pl.DataFrame:
    """Per manager: when every co-lender's mark moved by more than `moved` pts (same direction), how often was
    this manager's mark unchanged (|change| < `still`)?"""
    nxt = p.select(pl.col("ddate").alias("next"), "key", "manager", pl.col("price").alias("pn"))
    c = p.join(nxt, on=["next", "key", "manager"], how="inner").with_columns((pl.col("pn") - pl.col("price")).alias("chg"))
    c = c.with_columns(pl.len().over(_G).alias("n"))
    c = c.filter(pl.col("n") >= 2)
    # every OTHER manager moved by > moved in the same direction
    s_up = (pl.col("chg") > moved).cast(pl.Int32).sum().over(_G) - (pl.col("chg") > moved).cast(pl.Int32)
    s_dn = (pl.col("chg") < -moved).cast(pl.Int32).sum().over(_G) - (pl.col("chg") < -moved).cast(pl.Int32)
    c = c.with_columns(((s_up == pl.col("n") - 1) | (s_dn == pl.col("n") - 1)).alias("peers_moved"))
    opp = c.filter(pl.col("peers_moved"))
    return (opp.group_by("manager").agg(pl.len().alias("opportunities"), (pl.col("chg").abs() < still).sum().alias("unchanged"))
            .with_columns((pl.col("unchanged") / pl.col("opportunities")).alias("stale_rate")).sort("opportunities", descending=True))


def clean(obj):
    """JSON-safe: NaN/inf -> None."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def high_marker_follows(prices: pl.DataFrame, drop: float = 5.0, horizon_q: int = 4) -> pl.DataFrame:
    """Composition-proof version of Q3. For each borrower-date with >= 2 managers, follow the HIGHEST marker's
    OWN price: event = it falls by >= `drop` within `horizon_q` quarters (it must still mark the loan at some
    point in the window, so exits are not counted as markdowns). Compared across range buckets within price
    buckets of the high mark, so a lower starting level cannot explain the result."""
    p = quarterly(prices)
    g = with_peers(p).with_columns(
        (pl.col("price").max().over(_G) - pl.col("price").min().over(_G)).alias("range"),
        pl.col("price").max().over(_G).alias("hi_price"))
    hi = g.filter(pl.col("price") == pl.col("hi_price")).unique(_G, keep="first").select("ddate", "key", "manager", "hi_price", "range", "n_mgr")
    last = p["ddate"].max()
    hi = hi.filter(pl.col("ddate").dt.offset_by(f"{3 * horizon_q}mo").dt.month_end() <= last)
    fut = (hi.select("ddate", "key", "manager").join(p.select(pl.col("ddate").alias("fdate"), "key", "manager", pl.col("price").alias("fp")), on=["key", "manager"])
           .filter((pl.col("fdate") > pl.col("ddate")) & (pl.col("fdate") <= pl.col("ddate").dt.offset_by(f"{3 * horizon_q}mo").dt.month_end()))
           .group_by(["ddate", "key", "manager"]).agg(pl.col("fp").min().alias("fmin")))
    out = hi.join(fut, on=["ddate", "key", "manager"], how="inner")
    return out.with_columns(((pl.col("hi_price") - pl.col("fmin")) >= drop).alias("event"),
                            pl.col("hi_price").cut([95, 98, 99.5], labels=["<95", "95-98", "98-99.5", ">=99.5"]).alias("level"),
                            pl.col("range").cut([1, 2, 5], labels=["<=1", "1-2", "2-5", ">5"]).alias("range_bucket"))


def stratified_lift(ev: pl.DataFrame, draws: int = 400, seed: int = 3) -> dict:
    """Event rate for range > 5 vs range <= 1, standardised to the level mix of the range > 5 group
    (direct standardisation), with a borrower-cluster bootstrap CI for the ratio."""
    def stat(df: pl.DataFrame) -> tuple[float, float]:
        t = df.group_by(["level", "range_bucket"]).agg(pl.col("event").mean().alias("r"), pl.len().alias("n"))
        wide = t.filter(pl.col("range_bucket") == ">5")
        tight = t.filter(pl.col("range_bucket") == "<=1").select("level", pl.col("r").alias("r0"))
        j = wide.join(tight, on="level", how="inner")
        if j.height == 0 or j["n"].sum() == 0:
            return float("nan"), float("nan")
        w = j["n"] / j["n"].sum()
        return float((w * j["r"]).sum()), float((w * j["r0"]).sum())

    r1, r0 = stat(ev)
    keys = ev.select("key").unique().sort("key")   # sorted: unique() order is not stable
    ratios = []
    for i in range(draws):
        s = keys.sample(keys.height, with_replacement=True, seed=seed + i).join(ev, on="key")
        a, b = stat(s)
        if b and b > 0 and not math.isnan(a):
            ratios.append(a / b)
    ratios.sort()
    table = (ev.group_by(["range_bucket"]).agg(pl.len().alias("n"), pl.col("event").mean().alias("event_rate"), pl.col("key").n_unique().alias("borrowers"))
             .sort("range_bucket"))
    return {"n": ev.height, "events": int(ev["event"].sum()), "rate_range_gt5": r1, "rate_range_le1_same_level_mix": r0,
            "lift": r1 / r0 if r0 else None, "lift_ci95": [ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]] if ratios else None,
            "by_range": table.to_dicts()}
