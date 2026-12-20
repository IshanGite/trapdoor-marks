"""Score a frozen forecast once the next quarter's filings exist, then decide F1 over the four books.

Reads the frozen files; never refits anything. Each score is written once, with the rows it came from, and `decide`
pools those rows, so data that arrives later cannot change a book already scored.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import model, positions as P
from .navlead import next_change, partial_ic

BOOKS = (date(2026, 9, 30), date(2026, 12, 31), date(2027, 3, 31), date(2027, 6, 30))
PUBLISH_DAYS = 31   # a forecast must be public within this many days of the close of the quarter it forecasts
MIN_BOOKS = 3       # fewer frozen books than this: no decision. Also the number the challenger must win.
ALPHA = 0.05


def load(dest: Path) -> tuple[pl.DataFrame, pl.DataFrame | None, dict]:
    """Refuses a file that no longer matches its recorded hash."""
    meta = json.loads((dest / "meta.json").read_text())
    for f, k in (("forecast.csv", "forecast_sha256"), ("funds.csv", "funds_sha256")):
        if k in meta and hashlib.sha256((dest / f).read_bytes()).hexdigest() != meta[k]:
            raise ValueError(f"{dest / f} was changed after it was frozen")
    funds = pl.read_csv(dest / "funds.csv") if "funds_sha256" in meta else None
    return pl.read_csv(dest / "forecast.csv", schema_overrides={"asof": pl.Date}), funds, meta


def quarter_after(asof: date, h: int = 1) -> date:
    return pl.DataFrame({"d": [asof]}).select(P.qend(pl.col("d"), h))["d"][0]


def outcomes(frozen: pl.DataFrame, panel: pl.DataFrame, quality: pl.DataFrame, h: int, published: date | None = None) -> pl.DataFrame:
    """Attach the outcome to each frozen loan. Funds whose outcome filing was public by `published` are dropped."""
    asof = frozen["asof"][0]
    end = quarter_after(asof, h)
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


def fund_outcomes(ranks: pl.DataFrame, hist: pl.DataFrame, asof: date, published: date) -> pl.DataFrame:
    """Attach the NAV change to each ranked fund. Funds whose outcome filing was public by `published` are dropped, as for loans."""
    early = hist.filter((pl.col("ddate") > asof) & (pl.col("filed") <= published))["cik"].unique()
    ranks = ranks.filter(~pl.col("cik").is_in(early.implode())).sort("cik")
    return ranks.join(next_change(hist, ranks, asof), on="cik", maintain_order="left").with_columns(pl.lit(str(asof)).alias("quarter"))


def run(dest: Path, published: date, panel: pl.DataFrame, quality: pl.DataFrame, hist: pl.DataFrame, h: int = 1) -> dict:
    """Score one book, once. h=4 scores the loans' four-quarter forecast only; it decides nothing."""
    tag = "" if h == 1 else f"_{h}q"
    target = dest / f"score{tag}.json"
    if target.exists():
        raise FileExistsError(f"{target} exists; a book is scored once")
    out, ranks, meta = load(dest)
    asof = date.fromisoformat(meta["asof"])
    if published > quarter_after(asof) + timedelta(days=PUBLISH_DAYS):
        raise ValueError(f"the {asof} book was published too late to count; report it as missed")
    d = outcomes(out, panel, quality, h, published)
    rows = {f"scored_loans{tag}.csv": d.select("cik", "borrower", "ddate", "state", *[c for c in d.columns if c.startswith("p_") and c.endswith(f"_{h}q")])}
    res = {"asof": str(asof), "published": str(published), "forecast_sha256": meta["forecast_sha256"], "loans_frozen": out.height, f"loans_{h}q": loans(d, h)}
    if h == 1 and ranks is not None:
        f = fund_outcomes(ranks, hist, asof, published)
        rows["scored_funds.csv"] = f
        res |= {"funds_frozen": ranks.height, "funds": funds(f)}
    for name, x in rows.items():
        (dest / name).write_text(x.write_csv())
    res["rows_sha256"] = {name: hashlib.sha256((dest / name).read_bytes()).hexdigest() for name in rows}
    target.write_text(json.dumps(res, indent=1) + "\n")
    return res


def decide(dests: list[Path]) -> dict:
    """F1's two decisions, from every frozen book, after the last has been scored."""
    ls, fs, books = [], [], []
    for dest in sorted(dests):
        res = json.loads((dest / "score.json").read_text())
        for name, sha in res["rows_sha256"].items():
            if hashlib.sha256((dest / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f"{dest / name} was changed after it was scored")
        books.append(date.fromisoformat(res["asof"]))
        ls.append(pl.read_csv(dest / "scored_loans.csv", schema_overrides={"ddate": pl.Date}))
        fs.append(pl.read_csv(dest / "scored_funds.csv", schema_overrides={"nav_change": pl.Float64}))
    if len(set(books)) < len(books) or not set(books) <= set(BOOKS):
        raise ValueError(f"not F1's books: {[str(b) for b in books]}")
    out: dict = {"books": [str(b) for b in books], "missed": [str(b) for b in BOOKS if b not in books]}
    if len(books) < MIN_BOOKS:
        return out | {"decision": "none: too few books were frozen"}
    pooled, each = loans(pl.concat(ls), 1), [loans(x, 1) for x in ls]
    gain = lambda r: r["models"]["p_challenger_1q"]["gain_over_own_price"]
    wins = sum(gain(r)["mean"] > 0 for r in each)
    f = funds(pl.concat(fs))
    return out | {"loans": pooled, "challenger_gain_by_book": [gain(r)["mean"] for r in each], "books_won": wins, "funds": f,
                  "adopt_challenger": gain(pooled)["ci95_borrower"][0] > 0 and wins >= MIN_BOOKS, "fund_signal_supported": f["p_one_sided"] < ALPHA}
