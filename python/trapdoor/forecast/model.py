"""Markdown probability models and their walk-forward scores. Specifications were fixed before any score was seen.

base    the event rate so far
bucket  the event rate so far in four price buckets
own     logistic in the discount from par. THE BENCHMARK.
full    own + spread, PIK, last quarter's price change, fair value against cost, and the BDC's own past event rate
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .positions import qend

BUCKETS = (95.0, 97.0, 98.5, 99.5)
RIDGE = 10.0
PRIOR_N = 200.0   # loans' worth of weight on the overall rate when estimating one BDC's rate


def fit_logit(x: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    b = np.zeros(x.shape[1])
    b[0] = np.log(y.mean() / (1 - y.mean()))
    pen = np.full(x.shape[1], ridge)
    pen[0] = 0.0
    for _ in range(60):
        p = sigmoid(x @ b)
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + np.diag(pen), x.T @ (y - p) - pen * b)
        b += np.clip(step, -2, 2)
        if np.abs(step).max() < 1e-9:
            return b
    raise RuntimeError("logit did not converge")


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def raw_features(d: pl.DataFrame, bdc_rate: dict[int, float], base: float) -> np.ndarray:
    spread = d["spread"].to_numpy().astype(float)
    chg = d["chg"].to_numpy().astype(float)
    rate = np.array([bdc_rate.get(c, base) for c in d["cik"]])
    return np.column_stack([
        np.clip(100 - d["px"].to_numpy(), 0, 5), np.nan_to_num(np.clip(spread, 0, 0.12), nan=0.0), np.isnan(spread), d["pik"].to_numpy(),
        np.nan_to_num(np.clip(chg, -5, 5), nan=0.0), np.isnan(chg), d["vs_cost"].to_numpy(), np.log(rate / (1 - rate))]).astype(float)


def predict(train: pl.DataFrame, test: pl.DataFrame) -> dict[str, np.ndarray]:
    y = train["y"].to_numpy().astype(float)
    base = y.mean()
    out = {"base": np.full(test.height, base)}
    tb, sb = np.digitize(train["px"].to_numpy(), BUCKETS[1:]), np.digitize(test["px"].to_numpy(), BUCKETS[1:])
    cell = np.array([(y[tb == i].sum() + 20 * base) / ((tb == i).sum() + 20) for i in range(len(BUCKETS))])
    out["bucket"] = cell[sb]
    by = train.group_by("cik").agg(pl.col("y").sum().alias("k"), pl.len().alias("n"))
    bdc = {c: (k + PRIOR_N * base) / (n + PRIOR_N) for c, k, n in by.iter_rows()}
    a, b = raw_features(train, bdc, base), raw_features(test, bdc, base)
    mu, sd = a.mean(0), a.std(0)
    sd[sd == 0] = 1.0
    a, b = (a - mu) / sd, (b - mu) / sd
    for name, cols in (("own", [0]), ("full", list(range(a.shape[1])))):
        xa, xb = np.column_stack([np.ones(len(a)), a[:, cols]]), np.column_stack([np.ones(len(b)), b[:, cols]])
        out[name] = sigmoid(xb @ fit_logit(xa, y))
    return out


def label(d: pl.DataFrame, exit_is_no_event: bool = True) -> pl.DataFrame:
    keep = ["markdown", "held", "exit"] if exit_is_no_event else ["markdown", "held"]
    return d.filter(pl.col("state").is_in(keep)).with_columns((pl.col("state") == "markdown").alias("y"))


def walk_forward(d: pl.DataFrame, h: int, min_train_events: int = 50) -> pl.DataFrame:
    """Each start date t is predicted from loans whose whole outcome window had closed by t."""
    parts = []
    for t in sorted(d["ddate"].unique()):
        train, test = d.filter(qend(pl.col("ddate"), h) <= t), d.filter(pl.col("ddate") == t)
        if train.height and train["y"].sum() >= min_train_events:
            parts.append(test.with_columns(*[pl.Series(f"p_{k}", v) for k, v in predict(train, test).items()]))
    return pl.concat(parts)


def auc(y: np.ndarray, p: np.ndarray) -> float:
    r = pl.Series(p).rank("average").to_numpy()
    n1 = y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.where(y, np.log(p), np.log(1 - p))


def score(w: pl.DataFrame, draws: int = 2000, seed: int = 7) -> dict:
    y = w["y"].to_numpy()
    out: dict = {"n": w.height, "events": int(y.sum()), "start_dates": w["ddate"].n_unique(), "models": {}}
    for m in ("base", "bucket", "own", "full"):
        p = w[f"p_{m}"].to_numpy()
        r = {"logloss": float(logloss(y, p).mean()), "brier": float(((p - y) ** 2).mean()), "mean_p": float(p.mean())}
        if m != "base":
            # average within each date, so ranking is judged among loans available at the same time
            days = [g for _, g in w.group_by("ddate", maintain_order=True)]
            r["auc"] = float(np.mean([auc(g["y"].to_numpy(), g[f"p_{m}"].to_numpy()) for g in days]))
            top = [g.sort(f"p_{m}", "cik", "borrower", descending=[True, False, False]).head(g.height // 10) for g in days]
            r["top_decile_capture"] = float(sum(g["y"].sum() for g in top) / y.sum())
        out["models"][m] = r
    gain = logloss(y, w["p_own"].to_numpy()) - logloss(y, w["p_full"].to_numpy())
    out["gain_full_over_own"] = {"mean": float(gain.mean()), "ci95_borrower": cluster_ci(gain, w["borrower"], draws, seed),
                                 "ci95_date": cluster_ci(gain, w["ddate"].cast(pl.String), draws, seed),
                                 "by_date": {str(t): float(v) for t, v in w.with_columns(pl.Series("g", gain)).group_by("ddate").agg(pl.col("g").mean()).sort("ddate").iter_rows()}}
    return out


def cluster_ci(v: np.ndarray, cluster: pl.Series, draws: int, seed: int) -> list[float]:
    s = pl.DataFrame({"c": cluster, "v": v}).group_by("c").agg(pl.col("v").sum(), pl.len().alias("n")).sort("c")
    a, n = s["v"].to_numpy(), s["n"].to_numpy()
    i = np.random.default_rng(seed).integers(0, len(a), (draws, len(a)))
    return [float(q) for q in np.quantile(a[i].sum(1) / n[i].sum(1), [0.025, 0.975])]
