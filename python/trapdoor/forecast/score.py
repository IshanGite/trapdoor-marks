"""Score a frozen forecast once the next quarter's filings exist. Reads the frozen file; never refits anything."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from . import model, positions as P
from .navlead import partial_ic


def load(dest: Path) -> tuple[pl.DataFrame, pl.DataFrame | None, dict]:
    """Refuses a file that no longer matches its recorded hash."""
    meta = json.loads((dest / "meta.json").read_text())
    for f, k in (("forecast.csv", "forecast_sha256"), ("funds.csv", "funds_sha256")):
        if k in meta and hashlib.sha256((dest / f).read_bytes()).hexdigest() != meta[k]:
            raise ValueError(f"{dest / f} was changed after it was frozen")
    funds = pl.read_csv(dest / "funds.csv") if "funds_sha256" in meta else None
    return pl.read_csv(dest / "forecast.csv", schema_overrides={"asof": pl.Date}), funds, meta


def outcomes(frozen: pl.DataFrame, panel: pl.DataFrame, quality: pl.DataFrame, h: int, published: date | None = None) -> pl.DataFrame:
    """Attach the outcome to each frozen loan. Funds whose outcome filing was public by `published` are dropped."""
    asof = frozen["asof"][0]
    end = pl.DataFrame({"d": [asof]}).select(P.qend(pl.col("d"), h))["d"][0]
    d = P.link(P.schedules(panel, quality, end))
    if published is not None:
        early = d.filter((pl.col("ddate") > asof) & (pl.col("filed") <= published))["cik"].unique()
        frozen = frozen.filter(~pl.col("cik").is_in(early.implode()))
    names = d.select("cik", "root", pl.col("borrower").alias("_b")).unique()
    start = (frozen.join(names, on=["cik", "root"], how="left").with_columns(pl.coalesce("_b", "borrower").alias("borrower"), pl.col("asof").alias("ddate"))
             .rename({"price": "px", "value_to_cost": "fc"}).drop("_b"))
    return P.outcomes(start, P.price(d, P.OUTCOME_BAND, need_rate=False), d.select("cik", "borrower", "ddate").unique(), d.select("cik", "ddate").unique(), h)


def loans(d: pl.DataFrame, h: int, draws: int = 2000, seed: int = 7) -> dict:
    states = dict(d["state"].value_counts().sort("state").iter_rows())
    d = model.label(d)
    y = d["y"].to_numpy()
    cols = [c for c in (f"p_baserate_{h}q", f"p_markdown_{h}q", f"p_challenger_{h}q") if c in d.columns]
    ll = {c: model.logloss(y, d[c].to_numpy()) for c in cols}
    out = {"states": states, "n": d.height, "events": int(y.sum()), "actual_rate": float(y.mean()),
           "models": {c: {"mean_p": float(d[c].mean()), "logloss": float(ll[c].mean()), "auc": model.auc(y, d[c].to_numpy())} for c in cols}}
    own = f"p_markdown_{h}q"
    for c in cols:
        if c != own:
            g = ll[own] - ll[c]
            out["models"][c]["gain_over_own_price"] = {"mean": float(g.mean()), "ci95_borrower": model.cluster_ci(g, d["borrower"], draws, seed)}
    return out


def funds(d: pl.DataFrame, draws: int = 20000, seed: int = 7) -> dict:
    """`d` has quarter, the three frozen ranks, and nav_change. One-sided permutation test within quarter."""
    ctrl = ["rank_nav_1q", "rank_nav_3q"]
    g = [x.with_columns((-pl.col("rank_discount")).alias("discount")) for _, x in d.drop_nulls("nav_change").group_by("quarter", maintain_order=True)]
    stat = float(np.mean([partial_ic(x, "nav_change", ctrl) for x in g]))
    # permute the discount's residual, which keeps its relation to the controls fixed
    rng, null = np.random.default_rng(seed), np.zeros(draws)
    for x in g:
        z = np.column_stack([np.ones(x.height), x.select(pl.col(ctrl).rank()).to_numpy()])
        a, b = (v - z @ np.linalg.lstsq(z, v, rcond=None)[0] for v in (x["discount"].rank().to_numpy(), x["nav_change"].rank().to_numpy()))
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        null += rng.permuted(np.tile(a, (draws, 1)), axis=1) @ b / len(g)
    return {"funds": [x.height for x in g], "partial_ic": stat, "p_one_sided": float((1 + (null <= stat).sum()) / (1 + draws)),
            "raw_ic_discount": float(np.mean([partial_ic(x, "nav_change", []) for x in g]))}
