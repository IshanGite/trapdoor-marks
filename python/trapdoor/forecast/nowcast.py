"""Can public markets say which marks are about to fall?

Year-end marks reach EDGAR weeks after the quarter closes. By then the quarter's public returns are known, so a forecast
made in that window may use them. Two candidates, each judged against own price alone (the benchmark in model.py):

sector    own + software flag + "industry unknown" flag
nowcast   sector + loan-index return over the quarter + software flag x software-equity return over the quarter

SPECIFICATION FIXED before any score was seen. It is still not a clean test: the author already knew that 2026 Q1 was a
software shock, and chose a software flag for that reason. Only the registered forecasts can settle it.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from . import model
from .positions import qend

SOFTWARE = r"(?i)software|\bIT services\b|information technology|internet services"
LOANS, EQUITY = "BKLN", "IGV"    # senior-loan ETF, software-equity ETF
INFORMATIVE = 0.05               # a BDC whose descriptions name software on over 5% of rows is taken to name industries
SPECS = {"sector": ["disc", "soft", "unknown"], "nowcast": ["disc", "soft", "unknown", "loan_ret", "soft_x_equity"]}
RET_CAP = 0.30


def software_labels(sched: pl.DataFrame) -> pl.DataFrame:
    """(root, ddate) -> soft, unknown. Uses schedules dated on or before ddate only, from every lender."""
    s = sched.with_columns(pl.col("raw_ident").str.contains(SOFTWARE).alias("_s"))
    names = s.group_by("cik", "ddate").agg((pl.col("_s").mean() > INFORMATIVE).alias("_inf"))
    r = s.join(names, on=["cik", "ddate"]).group_by("root", "ddate").agg(pl.col("_s").any(), pl.col("_inf").any()).sort("root", "ddate")
    return r.with_columns(pl.col("_s").cum_max().over("root").alias("soft"), pl.col("_inf").cum_max().over("root").alias("_k")).select(
        "root", "ddate", "soft", (~(pl.col("_k") | pl.col("soft"))).alias("unknown"))


def quarter_returns(prices: pl.DataFrame, starts: list[date], name: str) -> pl.DataFrame:
    """Total return from the last close on or before t to the last close on or before the next quarter-end."""
    q = pl.DataFrame({"ddate": sorted(starts)}).with_columns(qend(pl.col("ddate"), 1).alias("end"))
    p = prices.select("date", "adjClose").sort("date")
    a = q.sort("ddate").join_asof(p.rename({"adjClose": "a"}), left_on="ddate", right_on="date", strategy="backward", tolerance="7d")
    b = q.sort("end").join_asof(p.rename({"adjClose": "b"}), left_on="end", right_on="date", strategy="backward", tolerance="7d")
    return a.select("ddate", "a").join(b.select("ddate", "b"), on="ddate").select("ddate", (pl.col("b") / pl.col("a") - 1).alias(name))


def attach(d: pl.DataFrame, labels: pl.DataFrame, loans: pl.DataFrame, equity: pl.DataFrame) -> pl.DataFrame:
    days = d["ddate"].unique().to_list()
    out = (d.join(labels, on=["root", "ddate"], how="left").join(quarter_returns(loans, days, "loan_ret"), on="ddate", how="left")
           .join(quarter_returns(equity, days, "eq"), on="ddate", how="left"))
    if out.select(pl.any_horizontal(pl.col("soft", "unknown", "loan_ret", "eq").is_null()).any()).item():
        raise ValueError("a label or a quarterly return is missing")
    return out.with_columns((100 - pl.col("px")).clip(0, 5).alias("disc"), (pl.col("soft").cast(pl.Float64) * pl.col("eq").clip(-RET_CAP, RET_CAP)).alias("soft_x_equity"))


def predict(train: pl.DataFrame, test: pl.DataFrame) -> dict[str, np.ndarray]:
    y = train["y"].to_numpy().astype(float)
    out = {}
    for name, cols in {"own": ["disc"], **SPECS}.items():
        a, b = (x.select(pl.col(cols).cast(pl.Float64)).to_numpy() for x in (train, test))
        mu, sd = a.mean(0), a.std(0)
        sd[sd == 0] = 1.0
        xa, xb = (np.column_stack([np.ones(len(z)), (z - mu) / sd]) for z in (a, b))
        out[name] = model.sigmoid(xb @ model.fit_logit(xa, y))
    return out


def walk_forward(d: pl.DataFrame, min_train_events: int = 50) -> pl.DataFrame:
    parts = []
    for t in sorted(d["ddate"].unique()):
        train, test = d.filter(qend(pl.col("ddate"), 1) <= t), d.filter(pl.col("ddate") == t)
        if train.height and train["y"].sum() >= min_train_events:
            parts.append(test.with_columns(*[pl.Series(f"p_{k}", v) for k, v in predict(train, test).items()]))
    return pl.concat(parts)


def _auc_by_date(w: pl.DataFrame, m: str) -> float:
    return float(np.mean([model.auc(g["y"].to_numpy(), g[f"p_{m}"].to_numpy()) for _, g in w.group_by("ddate", maintain_order=True)]))


def score(w: pl.DataFrame, last: date, draws: int = 2000, seed: int = 7) -> dict:
    y = w["y"].to_numpy()
    out: dict = {"n": w.height, "events": int(y.sum()), "models": {}}
    out["by_date"] = [{k: (str(v) if isinstance(v, date) else v) for k, v in r.items()} for r in
                      w.group_by("ddate").agg(pl.len().alias("n"), pl.col("y").mean(), *[pl.col(f"p_{m}").mean() for m in ("own", *SPECS)], pl.col("loan_ret").first(), pl.col("eq").first()).sort("ddate").to_dicts()]
    base = model.logloss(y, w["p_own"].to_numpy())
    for m in ("own", *SPECS):
        r = {"logloss": float(model.logloss(y, w[f"p_{m}"].to_numpy()).mean()), "auc": _auc_by_date(w, m)}
        if m != "own":
            g = base - model.logloss(y, w[f"p_{m}"].to_numpy())
            x = w.with_columns(pl.Series("g", g))
            before = x.filter(pl.col("ddate") < last)
            r |= {"gain": float(g.mean()), "gain_ci95_borrower": model.cluster_ci(g, w["borrower"], draws, seed), "gain_ci95_date": model.cluster_ci(g, w["ddate"].cast(pl.String), draws, seed),
                  "gain_before_last_date": float(before["g"].mean()), "gain_before_last_date_ci95_borrower": model.cluster_ci(before["g"].to_numpy(), before["borrower"], draws, seed),
                  "gain_by_date": {str(a): float(b) for a, b in x.group_by("ddate").agg(pl.col("g").mean()).sort("ddate").iter_rows()}}
        out["models"][m] = r
    return out
