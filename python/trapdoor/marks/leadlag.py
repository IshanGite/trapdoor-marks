"""EXPLORATORY. Does a co-lender's mark lead yours?

Everything here was designed after seeing the data and after the M1 result, so none of it is confirmatory.

Why "co-lender's mark" and not "disagreement": for the manager with the highest mark,
gap = own price - co-lenders' price. Holding the own price fixed, a wide gap and a low co-lender mark are the
same information, so these data cannot say that spread of opinion matters in itself.

Unit: one borrower-date with 2+ managers; follow the highest marker (ties broken by manager name) for 4 quarters.
Start dates are capped by LAST_START, which is before M1's first confirmatory date.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import polars as pl

from . import repair, research as R

LAST_START = date(2025, 12, 31)
CUTOFF = date(2026, 6, 30)
DROP, HORIZON, WIDE, TIGHT = 5.0, 4, 5.0, 1.0
KNOTS = (90.0, 95.0, 98.0, 99.5)
PAR = 100.0
SPECS = ("spline", "linear")
_KEY = ["ddate", "key", "manager"]


def _qend(col: pl.Expr, q: int) -> pl.Expr:
    return col.dt.offset_by(f"{3 * q}mo").dt.month_end()


def frame(prices: pl.DataFrame, last_start: date = LAST_START, horizon: int = HORIZON, drop: float = DROP) -> pl.DataFrame:
    """Rows for every high marker, INCLUDING those that stop marking the loan (vanished, event = null)."""
    if last_start > LAST_START:
        raise ValueError("start dates from 2026 on belong to the registered forward test")
    p = R.quarterly(prices.filter(pl.col("ddate") <= CUTOFF))
    g = R.with_peers(p)
    over = ["ddate", "key"]
    hi = (g.sort("ddate", "key", "price", "manager", descending=[False, False, True, False])
          .with_columns(pl.col("price").max().over(over).alias("own"), pl.col("price").min().over(over).alias("low"),
                        pl.col("price").median().over(over).alias("med"))
          .unique(over, keep="first", maintain_order=True)
          .select(*_KEY, "own", "low", "med", pl.col("peer"), "n_mgr")
          .with_columns((pl.col("own") - pl.col("low")).alias("range"), (pl.col("own") - pl.col("peer")).alias("gap")))
    hi = hi.filter((pl.col("ddate") <= last_start) & (_qend(pl.col("ddate"), horizon) <= p["ddate"].max()))
    fut = (hi.select(_KEY).join(p.select(pl.col("ddate").alias("fdate"), "key", "manager", pl.col("price").alias("fp")), on=["key", "manager"])
           .filter((pl.col("fdate") > pl.col("ddate")) & (pl.col("fdate") <= _qend(pl.col("ddate"), horizon)))
           .group_by(_KEY).agg(pl.col("fp").min().alias("fmin")))
    out = hi.join(fut, on=_KEY, how="left").sort("ddate", "key")
    return out.with_columns(((pl.col("own") - pl.col("fmin")) >= drop).alias("event"), pl.col("fmin").is_null().alias("vanished"))


# ---------- standardised lift ----------

def _bucket(col: str) -> pl.Expr:
    return pl.col(col).cut([95, 98, 99.5]).cast(pl.String)


def strata(name: str) -> pl.Expr:
    return {
        "own mark, 4 buckets (M1's design)": _bucket("own"),
        "own mark, 0.5-pt bins": (pl.col("own") * 2).floor().cast(pl.String),
        "own mark x start date": _bucket("own") + "@" + pl.col("ddate").cast(pl.String),
        "median mark, 4 buckets": _bucket("med"),
        "lowest co-lender mark, 4 buckets": _bucket("low"),
    }[name].alias("stratum")


def lift(df: pl.DataFrame, by: str, y: str = "event", draws: int = 1000, seed: int = 3) -> dict:
    """Event rate for range > 5 over range <= 1, standardised to the wide group's stratum mix; borrower bootstrap."""
    d = df.filter(((pl.col("range") > WIDE) | (pl.col("range") <= TIGHT)) & pl.col(y).is_not_null()).with_columns(strata(by))
    d = d.with_columns(pl.col("stratum").rank("dense").cast(pl.Int64).alias("s"), pl.col("key").rank("dense").cast(pl.Int64).alias("k"))
    s = d["s"].to_numpy() - 1
    k = d["k"].to_numpy() - 1
    wide = (d["range"] > WIDE).to_numpy()
    ev = d[y].cast(pl.Float64).to_numpy()
    S, K = int(s.max()) + 1, int(k.max()) + 1

    def stat(w: np.ndarray) -> float:
        n1 = np.bincount(s, w * wide, S)
        n0 = np.bincount(s, w * ~wide, S)
        e1 = np.bincount(s, w * wide * ev, S)
        e0 = np.bincount(s, w * ~wide * ev, S)
        both = (n1 > 0) & (n0 > 0)
        if not both.any():
            return float("nan")
        num = e1[both].sum()
        den = (n1[both] * e0[both] / n0[both]).sum()
        return num / den if den > 0 else float("inf")

    point = stat(np.ones(len(s)))
    rng = np.random.default_rng(seed)
    boot = np.array([stat(np.bincount(rng.integers(0, K, K), minlength=K)[k].astype(float)) for _ in range(draws)])
    boot = boot[~np.isnan(boot)]
    return {"lift": float(point), "ci95": [float(np.quantile(boot, 0.025, method="lower")), float(np.quantile(boot, 0.975, method="higher"))],
            "n_wide": int(wide.sum()), "events_wide": int(ev[wide].sum())}


def attrition(df: pl.DataFrame) -> dict:
    """High markers that stop marking the loan are dropped by M1's design. Bound what that could hide."""
    groups = df.filter((pl.col("range") > WIDE) | (pl.col("range") <= TIGHT))
    rate = {name: float(groups.filter(f)["vanished"].mean()) for name, f in [("wide", pl.col("range") > WIDE), ("tight", pl.col("range") <= TIGHT)]}
    by = "own mark, 4 buckets (M1's design)"
    out = {"vanished_rate": rate}
    for name, expr in [("vanished_dropped", pl.col("event")), ("vanished_as_events", pl.col("event").fill_null(True)),
                       ("vanished_as_non_events", pl.col("event").fill_null(False)),
                       ("adversarial", pl.col("event").fill_null(pl.col("range") <= TIGHT))]:
        out[name] = lift(df.with_columns(expr.alias("y")), by, y="y")
    return out


# ---------- logistic regression ----------

def design(df: pl.DataFrame, with_gap: bool, spec: str = "spline") -> np.ndarray:
    """Marks are capped at par: a premium over par says nothing about distress, and almost no 2022 training loan was
    marked above it. Without the cap the own-mark benchmark extrapolates wildly and scores below chance out of sample."""
    own = np.minimum(df["own"].to_numpy(), PAR)
    cols = [np.ones(len(own))]
    if spec == "spline":
        cols += [own - 98] + [np.maximum(own - k, 0) for k in KNOTS]
    elif spec == "linear":
        cols += [PAR - own]
    else:
        raise ValueError(spec)
    if with_gap:
        gap = own - np.minimum(df["peer"].to_numpy(), PAR)
        cols += [np.minimum(gap, 2), np.maximum(gap - 2, 0), np.log(df["n_mgr"].to_numpy().astype(float))]
    return np.column_stack(cols)


def logit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-6, iters: int = 100) -> np.ndarray:
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b = b + step
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("logistic regression did not converge")


def predict(b: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.clip(1 / (1 + np.exp(-np.clip(X @ b, -30, 30))), 1e-6, 1 - 1e-6)


def gap_coefficient(df: pl.DataFrame) -> dict:
    """In-sample: log-odds per point of gap, with own-mark spline and start-date effects; SE two-way clustered by
    borrower and start date (few dates, so treat the z-score as rough)."""
    d = df.drop_nulls("event")
    dates = d["ddate"].to_numpy()
    FE = (dates[:, None] == np.unique(dates)[None, 1:]).astype(float)
    X = np.column_stack([design(d, False), d["gap"].to_numpy(), FE])
    y = d["event"].cast(pl.Float64).to_numpy()
    b = logit(X, y)
    p = predict(b, X)
    bread = np.linalg.pinv((X * (p * (1 - p))[:, None]).T @ X)
    score = X * (y - p)[:, None]

    def meat(groups: np.ndarray) -> np.ndarray:
        ids = np.unique(groups, return_inverse=True)[1]
        S = np.zeros((ids.max() + 1, X.shape[1]))
        np.add.at(S, ids, score)
        return S.T @ S * (len(S) / (len(S) - 1))

    key = d["key"].to_numpy().astype(str)
    both = np.char.add(key, np.datetime_as_string(dates, unit="D"))
    V = bread @ (meat(key) + meat(dates) - meat(both)) @ bread
    i = design(d, False).shape[1]
    se = math.sqrt(V[i, i])
    return {"log_odds_per_point": float(b[i]), "se_two_way": se, "z": float(b[i] / se), "n": d.height, "events": int(y.sum())}


def _logloss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _auc(p: np.ndarray, y: np.ndarray) -> float:
    return R.auc(pl.Series(p), pl.Series(y.astype(bool)))


def walk_forward(df: pl.DataFrame, test_from: date = date(2024, 1, 1), expanding: bool = False, spec: str = "spline", draws: int = 1000) -> dict:
    """Own mark alone vs own mark + co-lender gap, scored out of sample.

    A start date may train a model only if its whole outcome window had closed. Frozen: one fit on windows closed by
    2023-12-31, tested on 2024-01-01 onwards. Expanding: refit at every test date on everything closed by then."""
    d = df.drop_nulls("event").with_columns(_qend(pl.col("ddate"), HORIZON).alias("closes"))
    test = d.filter(pl.col("ddate") >= test_from)
    y = test["event"].cast(pl.Float64).to_numpy()
    preds = {False: np.zeros(test.height), True: np.zeros(test.height)}
    train_n = []
    for t in sorted(test["ddate"].unique()) if expanding else [None]:
        train = d.filter(pl.col("closes") <= (t if expanding else date(test_from.year - 1, 12, 31)))
        mask = (test["ddate"] == t).to_numpy() if expanding else np.ones(test.height, bool)
        train_n.append(train.height)
        for g in (False, True):
            b = logit(design(train, g, spec), train["event"].cast(pl.Float64).to_numpy())
            preds[g][mask] = predict(b, design(test, g, spec)[mask])
    keys = np.unique(test["key"].to_numpy().astype(str), return_inverse=True)[1]
    K = keys.max() + 1
    rows = [np.flatnonzero(keys == i) for i in range(K)]
    rng = np.random.default_rng(5)
    d_auc, d_ll = [], []
    for _ in range(draws):
        idx = np.concatenate([rows[i] for i in rng.integers(0, K, K)])
        if 0 < y[idx].sum() < len(idx):
            d_auc.append(_auc(preds[True][idx], y[idx]) - _auc(preds[False][idx], y[idx]))
        d_ll.append((_logloss(preds[False][idx], y[idx]) - _logloss(preds[True][idx], y[idx])).mean())
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    return {
        "train_rows": [min(train_n), max(train_n)], "test_rows": test.height, "test_events": int(y.sum()),
        "test_dates": test["ddate"].n_unique(),
        "auc_raw_own_price": float(_auc(-test["own"].to_numpy(), y)),
        "auc_own": float(_auc(preds[False], y)), "auc_own_plus_gap": float(_auc(preds[True], y)),
        "auc_gain": float(_auc(preds[True], y) - _auc(preds[False], y)), "auc_gain_ci95": q(d_auc),
        "logloss_own": float(_logloss(preds[False], y).mean()), "logloss_own_plus_gap": float(_logloss(preds[True], y).mean()),
        "logloss_gain": float((_logloss(preds[False], y) - _logloss(preds[True], y)).mean()), "logloss_gain_ci95": q(d_ll),
        "_per_row_gain": (_logloss(preds[False], y) - _logloss(preds[True], y)), "_keys": keys,
    }


def power(per_row_gain: np.ndarray, keys: np.ndarray, test_dates: int, k_dates: list[int], haircut: float = 1.0) -> dict:
    """Power of a one-sided 2.5% test that the frozen-model log-loss gain is positive, with k new start dates.
    Assumes the effect keeps its out-of-sample size (times `haircut`) and the borrower-clustered SE shrinks like
    1/sqrt(dates). Ignores shocks shared within a date, so it is optimistic."""
    mean = per_row_gain.mean()
    resid = np.bincount(keys, per_row_gain - mean)
    se = math.sqrt((resid ** 2).sum()) / len(per_row_gain)
    N = NormalDist()
    return {str(k): float(N.cdf(haircut * mean / (se * math.sqrt(test_dates / k)) - 1.96)) for k in k_dates}


def lift_power(full: dict, dates: int, k_dates: list[int]) -> dict:
    """Rough power of "the lift's 95% CI lower bound exceeds 1" with k new start dates, if the true lift equals the
    one in `full`. Takes the standard error of log(lift) from the borrower bootstrap and scales it by
    sqrt(dates / k). Ignores shocks shared within a date, so it is optimistic."""
    se = (math.log(full["ci95"][1]) - math.log(full["ci95"][0])) / (2 * 1.96)
    N = NormalDist()
    return {str(k): float(N.cdf(math.log(full["lift"]) / (se * math.sqrt(dates / k)) - 1.96)) for k in k_dates}


def m1_single_date_check(prices: pl.DataFrame) -> dict:
    """How often would M1's exact test pass on one historical start date, the size of its first evaluation?"""
    ev = R.high_marker_follows(prices.filter(pl.col("ddate") <= CUTOFF), drop=DROP, horizon_q=HORIZON).filter(pl.col("ddate") <= LAST_START)
    res = []
    for t in sorted(ev["ddate"].unique()):
        e = ev.filter(pl.col("ddate") == t)
        s = R.stratified_lift(e)
        res.append({"date": str(t), "wide_cases": e.filter(pl.col("range") > WIDE).height,
                    "passes": bool(s["lift_ci95"] and s["lift_ci95"][0] > 1)})
    return {"dates": len(res), "passes": sum(r["passes"] for r in res), "by_date": res}


def analyse(prices: pl.DataFrame) -> tuple[dict, dict]:
    df = frame(prices)
    seen = df.drop_nulls("event")
    names = ["own mark, 4 buckets (M1's design)", "own mark, 0.5-pt bins", "own mark x start date", "median mark, 4 buckets", "lowest co-lender mark, 4 buckets"]
    raw = {f"{mode}_{spec}": walk_forward(df, expanding=mode == "expanding", spec=spec) for mode in ("frozen", "expanding") for spec in SPECS}
    res = {
        "rows": seen.height, "events": int(seen["event"].sum()), "first_start": str(df["ddate"].min()), "last_start": str(df["ddate"].max()),
        "matching_ladder": {n: lift(seen, n) for n in names},
        "from_2024": {n: lift(seen.filter(pl.col("ddate") >= date(2024, 1, 1)), n) for n in names[:3]},
        "gap_coefficient": gap_coefficient(df),
        "walk_forward": {k: {a: b for a, b in v.items() if not a.startswith("_")} for k, v in raw.items()},
        "attrition": attrition(df),
    }
    return res, raw


def run(data: Path, out: Path, firms: dict[int, str]) -> dict:
    published = pl.read_parquet(data / "manager_prices.parquet").filter(pl.col("ddate") <= CUTOFF)
    panel = pl.read_parquet(data / "panel" / "*.parquet")
    quality = pl.read_parquet(data / "quality" / "*.parquet")
    repaired = repair.repaired_prices(panel, quality, firms, CUTOFF)
    results, raws = {}, {}
    for name, prices in [("m1_inputs", published), ("repaired_inputs", repaired)]:
        results[name], raws[name] = analyse(prices)
        results[name]["borrowers_with_2plus_managers"] = {
            str(r[0]): r[1] for r in prices.filter(R.QUARTER_END).group_by("ddate", "key").agg(pl.col("manager").n_unique().alias("m"))
            .filter(pl.col("m") >= 2).group_by("ddate").len().sort("ddate").iter_rows()}
    results["m1_single_date_check"] = m1_single_date_check(published)
    own = "own mark, 4 buckets (M1's design)"
    rep_res = results["repaired_inputs"]
    wide_dates = sum(r["wide_cases"] > 0 for r in results["m1_single_date_check"]["by_date"])
    results["m2_lift_test_power"] = {
        "lift_as_full_sample": lift_power(rep_res["matching_ladder"][own], wide_dates, [4, 6, 8, 12]),
        "lift_as_2024_on": {k: lift_power(rep_res["from_2024"][own], 6, [int(k)])[k] for k in ("4", "6", "8", "12")},
    }
    results["m2_logloss_test_power"] = {
        v: {label: power(raws["repaired_inputs"][v]["_per_row_gain"], raws["repaired_inputs"][v]["_keys"], raws["repaired_inputs"][v]["test_dates"], [2, 4, 6, 8], h)
            for label, h in [("effect_as_observed", 1.0), ("effect_halved", 0.5)]}
        for v in raws["repaired_inputs"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "leadlag.json").write_text(json.dumps(R.clean(results), indent=1) + "\n")
    return results
