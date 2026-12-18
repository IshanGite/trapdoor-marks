"""python -m trapdoor.forecast walkforward
python -m trapdoor.forecast nowcast                (needs a Tiingo key)
python -m trapdoor.forecast relval FILE.zip [FILE.zip ...]   (after `implied`, whose tickers and cached prices it uses)
python -m trapdoor.forecast explorer                (writes site/index.html)
python -m trapdoor.forecast prepare FILE.zip [FILE.zip ...]  (releases newer than the pinned ones)
python -m trapdoor.forecast freeze --asof 2026-09-30 --price-date 2027-01-08 --dest forecasts/2026-09-30 FILE.zip [...]
python -m trapdoor.forecast score --published 2027-01-15 --dest forecasts/2026-09-30 FILE.zip [...]
python -m trapdoor.forecast implied --asof 2026-09-30 --price-date 2026-12-17 FILE.zip [FILE.zip ...]
python -m trapdoor.forecast gap --asof 2026-09-30 FILE.zip   (after `implied`; forecast loss beside implied loss, kept local)
python -m trapdoor.forecast live                     (after `gap`; current prices, one request, writes nothing)"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import date
from pathlib import Path

import polars as pl

from ..marks import ingest, panel as panel_mod, quality as quality_mod
from . import explorer, freeze, funds, gap, holdings, implied, live, model, navlead, nowcast, positions, relval, score

ROOT = Path(__file__).resolve().parents[3]
BDC, FORWARD, RESULTS = ROOT / "data" / "bdc", ROOT / "data" / "forward", ROOT / "results"


def walkforward() -> None:
    panel = pl.read_parquet(BDC / "panel" / "*.parquet")
    quality = pl.read_parquet(BDC / "quality" / "*.parquet").unique(["adsh", "ddate"])
    out = {}
    for h in (1, 4):
        d = positions.build(panel, quality, h)
        out[f"h{h}_states"] = dict(d["state"].value_counts(normalize=True).sort("state").iter_rows())
        for name, keep in (("exit_is_no_event", True), ("exit_dropped", False)):
            out[f"h{h}_{name}"] = model.score(model.walk_forward(model.label(d, keep), h))
            g = out[f"h{h}_{name}"]["gain_full_over_own"]
            print(h, name, {m: round(v.get("auc", 0.5), 3) for m, v in out[f"h{h}_{name}"]["models"].items()}, "gain", round(g["mean"], 5), g["ci95_borrower"])
    (RESULTS / "forecast_walkforward.json").write_text(json.dumps(out, indent=1))


def run_nowcast() -> None:
    panel = pl.read_parquet(BDC / "panel" / "*.parquet")
    quality = pl.read_parquet(BDC / "quality" / "*.parquet").unique(["adsh", "ddate"])
    api = implied.Tiingo(ROOT / "data" / "prices")
    px = [api.daily(t, date(2022, 9, 1), positions.LAST_OPEN_DATE) for t in (nowcast.LOANS, nowcast.EQUITY)]
    labels = nowcast.software_labels(positions.schedules(panel, quality, positions.LAST_OPEN_START))
    d = nowcast.attach(model.label(positions.build(panel, quality, 1)), labels, *px)
    out = nowcast.score(nowcast.walk_forward(d), last=positions.LAST_OPEN_START)
    out["label_coverage"] = {"software": d["soft"].mean(), "unknown": d["unknown"].mean()}
    out["markdown_rate_last_date"] = dict(d.filter(pl.col("ddate") == positions.LAST_OPEN_START).group_by(pl.col("soft").cast(pl.String)).agg(pl.col("y").mean()).sort("soft").iter_rows())
    (RESULTS / "forecast_nowcast.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def implied_losses(zips: list[Path], asof: date, price_date: date, start: date = date(2022, 9, 1)) -> pl.DataFrame:
    from .._shared.sec import SecClient
    parts = []
    with tempfile.TemporaryDirectory() as tmp:
        for z in zips:
            parts.append(implied.fund_level(ingest.extract(z, Path(tmp) / z.stem), asof))
        SecClient().download("https://www.sec.gov/files/company_tickers_exchange.json", Path(tmp) / "t.json")
        funds = implied.combine(parts)
        tick = implied.common_tickers(json.loads((Path(tmp) / "t.json").read_text()), funds["cik"].to_list())
    api, rows = implied.Tiingo(ROOT / "data" / "prices"), []
    for cik, t in tick.iter_rows():
        p = api.daily(t, start, price_date)
        if p is not None and p["date"][-1] == price_date:   # a stale last price is a halted or delisted stock
            rows.append((cik, t, p["close"][-1], float((p["volume"] * p["close"]).tail(60).mean()) / 1e6))
    prices = pl.DataFrame(rows, schema=["cik", "ticker", "price", "adv_musd"], orient="row")
    r = implied.implied_loss(funds, prices)
    print("listed, not computed:", sorted(set(tick["ticker"]) - set(r["ticker"])))
    return r


def run_relval(zips: list[Path], price_end: date = date(2026, 12, 17)) -> None:
    hist = funds.check(funds.history(zips)).filter(pl.col("ddate") <= navlead.LAST_OUTCOME)
    f = hist.filter(pl.col("ddate") <= relval.LAST_RETURN_START)
    q = funds.quality(pl.read_parquet(BDC / "panel" / "*.parquet"), relval.LAST_RETURN_START)
    t = pl.read_parquet(ROOT / "data" / "implied.parquet").select("cik", "ticker")
    api = implied.Tiingo(ROOT / "data" / "prices")
    px = {k: api.daily(k, date(2022, 9, 1), price_end) for k in t["ticker"]}
    d = relval.add_returns(relval.add_signals(relval.panel(f, q, t, px)), px)
    out = {"power": relval.power(d.group_by("ddate").len().sort("ddate")["len"].to_list())} | relval.evaluate(d) | {"nav_lead": navlead.evaluate(n := navlead.attach(d, hist, px)), "nav_lead_robustness": navlead.robustness(n)}
    (ROOT / "data" / "relval.json").write_text(json.dumps(out, indent=1))   # not committed: derived from licensed price data
    print(json.dumps(out, indent=1))


def run_explorer() -> None:
    from ..marks.cli import firm_map
    quality = pl.read_parquet(BDC / "quality" / "*.parquet").unique(["adsh", "ddate"])
    s = positions.schedules(pl.read_parquet(BDC / "panel" / "*.parquet"), quality, positions.LAST_OPEN_DATE, row_keys=False)
    f, note = explorer.table(s, firm_map())
    data = explorer.payload(f, explorer.names(s, f["root"].unique().to_list()), note, positions.LAST_OPEN_DATE)
    page = (ROOT / "site" / "template.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
    (ROOT / "site" / "index.html").write_text(page)
    for mode in ("light", "dark"):
        (ROOT / "docs" / "img").mkdir(exist_ok=True)
        (ROOT / "docs" / "img" / f"pluralsight-{mode}.svg").write_text(explorer.story_svg(
            f, "pluralsight", date(2024, 6, 30), "Golub", "Ares", "Two lenders, one borrower, a 10-point disagreement",
            "Pluralsight senior debt: value each manager reported to the SEC, per 100 owed", mode == "dark"))
    print(note, len(page), "bytes")


def prepare(zips: list[Path]) -> None:
    for d in ("panel", "quality"):
        (FORWARD / d).mkdir(parents=True, exist_ok=True)
    for z in zips:
        with tempfile.TemporaryDirectory() as tmp:
            x = ingest.extract(z, Path(tmp))
            p = panel_mod.build(x)
            p.write_parquet(FORWARD / "panel" / f"{z.stem}.parquet")
            quality_mod.reconcile(p, panel_mod.reported_totals(x)).write_parquet(FORWARD / "quality" / f"{z.stem}.parquet")
            print(z.stem, p.height, "rows")


def everything() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Pinned releases, then newer ones."""
    read = lambda k: pl.concat([pl.read_parquet(f) for d in (BDC, FORWARD) for f in sorted((d / k).glob("*.parquet"))], how="diagonal_relaxed")
    return read("panel"), read("quality").unique(["adsh", "ddate"], keep="first", maintain_order=True)


def run_freeze(asof: date, price_date: date, dest: Path, zips: list[Path], price_end: date | None) -> None:
    """`price_end` is for rehearsals on past dates: it names the cached price file. Later prices are cut off before use."""
    panel, quality = everything()
    known = panel.filter(pl.col("filed") <= price_date)
    api = implied.Tiingo(ROOT / "data" / "prices")
    daily = lambda t: api.daily(t, date(2022, 9, 1), price_end or price_date).filter(pl.col("date") <= price_date)
    out, meta = freeze.forecast(known, quality, asof)
    out = out.with_columns(freeze.challenger(known, quality, asof, daily(nowcast.LOANS), daily(nowcast.EQUITY)))
    hist = funds.check(funds.history(zips)).filter((pl.col("filed") <= price_date) & (pl.col("ddate") <= asof))
    tick = pl.read_parquet(ROOT / "data" / "implied.parquet").select("cik", "ticker")
    ranks = freeze.fund_ranks(navlead.signals(hist, tick, {t: daily(t) for t in tick["ticker"]}, asof, price_date))
    sha = {z.name: hashlib.sha256(z.read_bytes()).hexdigest() for z in zips}
    print(json.dumps(freeze.write(out, {**meta, "price_date": str(price_date)}, sha, dest, ROOT, ranks), indent=1))


def run_score(dest: Path, published: date, zips: list[Path], price_end: date) -> None:
    out, ranks, meta = score.load(dest)
    panel, quality = everything()
    res = {"asof": meta["asof"], "published": str(published), "loans_1q": score.loans(score.outcomes(out, panel, quality, 1, published), 1)}
    api = implied.Tiingo(ROOT / "data" / "prices")
    nav = navlead.next_change(funds.check(funds.history(zips)), ranks, {t: api.daily(t, date(2022, 9, 1), price_end) for t in ranks["ticker"]}, date.fromisoformat(meta["asof"]))
    res["funds"] = score.funds(ranks.join(nav, on="cik").with_columns(pl.lit(meta["asof"]).alias("quarter")))
    (dest / "score.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def run_gap(asof: date, zips: list[Path]) -> None:
    panel, quality = everything()
    implied_now = pl.read_parquet(ROOT / "data" / "implied.parquet")
    drop, ratios = holdings.exclusions(panel, implied_now, zips, asof)
    panel = panel.join(drop, on=["adsh", "ident", "ddate"], how="anti")
    t, meta = gap.compute(panel, quality, implied_now, asof)
    t = t.join(ratios, on="cik", how="left", maintain_order="left")
    meta["second_schedule_rows"] = int(ratios["second_schedule_rows"].sum())
    t.write_parquet(ROOT / "data" / "gap.parquet")   # not committed: derived from licensed price data
    (ROOT / "data" / "gap.json").write_text(json.dumps(meta, indent=1))
    with pl.Config(tbl_rows=60, tbl_cols=12):
        print(t.select("ticker", "thin", *[(pl.col(c) * 100).round(1) for c in ("coverage", "low_share", "markdown_p", "forecast_loss", "implied_loss", "breakeven_share")]))
    print(json.dumps(meta, indent=1))
    full = t.filter(~pl.col("thin"))
    for label, x in (("funds with enough coverage", full), ("of those, holdings within 3% of the balance sheet", full.filter(pl.col("holdings_ratio").is_between(0.97, 1.03)))):
        print(x.height, label, "; medians", {c: round(x[c].median() * 100, 2) for c in ("forecast_loss", "implied_loss", "breakeven_share")},
              "; rank correlation of forecast with implied", round(x.select(pl.corr("forecast_loss", "implied_loss", method="spearman")).item(), 2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m trapdoor.forecast")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("walkforward")
    sub.add_parser("nowcast")
    sub.add_parser("explorer")
    sub.add_parser("live", help="discounts at current prices; writes nothing")
    i = sub.add_parser("implied")
    i.add_argument("--asof", type=date.fromisoformat, required=True)
    i.add_argument("--price-date", type=date.fromisoformat, required=True)
    i.add_argument("zips", nargs="+", type=Path)
    v = sub.add_parser("relval")
    v.add_argument("zips", nargs="+", type=Path)
    gp = sub.add_parser("gap")
    gp.add_argument("--asof", type=date.fromisoformat, required=True)
    gp.add_argument("zips", nargs="+", type=Path, help="the data sets holding the filings for --asof")
    pr = sub.add_parser("prepare")
    pr.add_argument("zips", nargs="+", type=Path)
    fr = sub.add_parser("freeze")
    fr.add_argument("--asof", type=date.fromisoformat, required=True)
    fr.add_argument("--price-date", type=date.fromisoformat, required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--published", type=date.fromisoformat, required=True)
    for x, need in ((fr, False), (sc, True)):
        x.add_argument("--price-end", type=date.fromisoformat, required=need)
        x.add_argument("--dest", type=Path, required=True)
        x.add_argument("zips", nargs="+", type=Path)
    a = ap.parse_args()
    if a.cmd == "gap":
        return run_gap(a.asof, a.zips)
    if a.cmd == "explorer":
        return run_explorer()
    if a.cmd == "live":
        return live.run(ROOT)
    if a.cmd == "prepare":
        return prepare(a.zips)
    if a.cmd == "freeze":
        return run_freeze(a.asof, a.price_date, a.dest, a.zips, a.price_end)
    if a.cmd == "score":
        return run_score(a.dest, a.published, a.zips, a.price_end)
    if a.cmd == "relval":
        return run_relval(a.zips)
    if a.cmd in ("walkforward", "nowcast"):
        {"walkforward": walkforward, "nowcast": run_nowcast}[a.cmd]()
        return
    r = implied_losses(a.zips, a.asof, a.price_date)
    out = ROOT / "data" / "implied.parquet"   # not committed: derived from licensed price data
    r.write_parquet(out)
    liquid = r.filter(pl.col("adv_musd") >= 2)
    with pl.Config(tbl_rows=60, tbl_cols=12):
        print(r.select("ticker", "price", "navps", *[(pl.col(c) * 100).round(1) for c in ("premium", "already_marked", "implied_loss")], pl.col("assets_per_nav").round(2), pl.col("adv_musd").round(1)))
    for n, x in (("all", r), ("trades $2m+/day", liquid)):
        print(n, x.height, {c: round(x[c].median() * 100, 1) for c in ("premium", "implied_loss", "already_marked")})


if __name__ == "__main__":
    main()
