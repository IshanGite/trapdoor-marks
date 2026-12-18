"""Data for the public explorer: what each manager says one borrower's senior debt is worth, quarter by quarter.

SEC filings only. A gap between two managers should mean a difference of opinion, so rows that differ for another reason are
left out: part-drawn lines (par is often the commitment, not the amount lent), loans reported in two currencies, junior debt,
and loans whose spread is far from the borrower's main loan. Found by reading the largest gaps by hand. Managers can still hold
different loans to one borrower, so a gap is a reason to open the two filings, not proof of disagreement."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date

import polars as pl

from . import positions as P

PART_DRAWN = r"(?i)revolv|delayed|unfunded|undrawn|commitment|\bLOC\b|line of credit"
JUNIOR = r"(?i)second lien|2nd lien|subordinated|mezzanine|unsecured|preferred"
COST_BAND = (0.9, 1.1)      # cost / par outside this: part-drawn, foreign currency, or bought at a deep discount
SPREAD_TOL = 0.01
# One-word names shared by unrelated borrowers, or not shown to be one borrower. From reading every one-word name.
AMBIGUOUS = {"azalea", "capstone", "continental", "cpi", "denali", "diamondback", "dorado", "equinox", "firebird", "investments", "logix", "maverick",
             "star", "summit", "tempo", "water"}
# Franklin BSP's Idera filings repeat one loan's value against the other loan's par for several quarters (1,435,000 on 6.9m).
ENDS = {"pluralsight": date(2024, 6, 30)}   # lenders took over in August 2024; the debt left after that is in layers priced 5 to 100
TAG_ERRORS = {("idera", "Franklin BSP")}
LABELS = {"capital": "Capital Southwest", "cion": "CION", "hancock": "OFS", "ofs": "OFS", "phenixfin": "PhenixFIN", "pimco": "PIMCO", "LS BDC Adviser": "Lafayette Square",
          "Crestline Management": "Crestline", "Mount Logan": "Logan Ridge", "Brightwood Capital Advisors": "Brightwood", "Redwood Capital Management": "Redwood",
          "Third Point Private Capital": "Third Point", "Willow Tree Capital Corp Advisors": "Willow Tree", "OHA (T. Rowe Price)": "T. Rowe Price OHA"}
NAMES = {"central": "CDK Global (Central Parent)", "plasma": "PathGroup (Plasma Buyer)", "kwor": "Alacrity Solutions (KWOR)", "kpsky": "BluSky (KPSKY)"}   # trade names as given in the filings
MIN_PAR, MIN_MANAGERS, MIN_QUARTERS, SPIKE = 1e6, 3, 4, 15.0


def display_name(root: str, idents: list[str]) -> str:
    """The root's words as the filings most often print them."""
    pat = re.compile(r"(?<!\w)" + r"[^A-Za-z0-9|]{1,3}".join(re.escape(w) for w in root.split()) + r"(?!\w)", re.I)
    hits = Counter(m.group(0).strip(" ,.") for s in idents if (m := pat.search(s)))
    mixed = Counter({k: v for k, v in hits.items() if k != k.upper() and k != k.lower()})
    return (mixed or hits or Counter([root.title()])).most_common(1)[0][0]


def table(sched: pl.DataFrame, firms: dict[int, str]) -> tuple[pl.DataFrame, dict]:
    d = sched.with_columns(pl.col("raw_ident").str.contains(PART_DRAWN).alias("part"), pl.col("cik").replace_strict(firms, default=None, return_dtype=pl.String).replace(LABELS).alias("firm")).drop_nulls("firm")
    d = d.filter(~pl.any_horizontal([(pl.col("root") == a) & (pl.col("firm") == b) for a, b in TAG_ERRORS]) & ~pl.any_horizontal([(pl.col("root") == a) & (pl.col("ddate") > t) for a, t in ENDS.items()]))
    k = ["cik", "root", "ddate"]
    d = d.filter(~pl.col("root").is_in(AMBIGUOUS) & ~pl.col("raw_ident").str.contains(JUNIOR) & (pl.col("cost") / pl.col("principal")).is_between(*COST_BAND))
    d = d.filter(~pl.col("part") | pl.col("part").all().over(k))
    main = d.drop_nulls("spread").sort("spread").with_columns(pl.col("principal").cum_sum().over("root", "ddate").alias("c"), pl.col("principal").sum().over("root", "ddate").alias("t")).filter(
        pl.col("c") >= pl.col("t") / 2).group_by("root", "ddate", maintain_order=True).agg(pl.col("spread").first().alias("main"))   # par-weighted median spread
    d = d.join(main, on=["root", "ddate"], how="left").filter(((pl.col("spread") - pl.col("main")).abs() <= SPREAD_TOL).fill_null(True))
    d = d.filter(pl.col("spread").is_not_null() | pl.col("spread").is_null().all().over("firm", "root", "ddate"))
    # one fund pricing two pieces of the same debt far apart means the debt is layered, so managers are not comparable that quarter
    r = d.filter((pl.col("principal") >= 2.5e5) & (pl.col("principal") >= 0.1 * pl.col("principal").max().over("cik", "root", "ddate"))).with_columns((pl.col("fair_value") / pl.col("principal") * 100).alias("_p"))
    layered = r.group_by("cik", "root", "ddate").agg((pl.col("_p").max() - pl.col("_p").min()).alias("g")).filter(pl.col("g") > SPIKE).select("root", "ddate").unique()
    d = d.join(layered, on=["root", "ddate"], how="anti")
    x = P.price(d.with_columns(pl.col("root").alias("borrower")), P.OUTCOME_BAND, need_rate=False).join(d.select("cik", "ddate", "adsh", "firm").unique(), on=["cik", "ddate"])
    f = x.group_by("root", "firm", "ddate").agg((pl.col("fv").sum() / pl.col("par").sum() * 100).alias("px"), pl.col("par").sum(), pl.col("cik").sort_by("par").last(), pl.col("adsh").sort_by("par").last(),
                                                pl.len().alias("funds")).filter(pl.col("par") >= MIN_PAR).sort("root", "firm", "ddate")
    a, b = pl.col("px").shift(1).over("root", "firm"), pl.col("px").shift(-1).over("root", "firm")
    others = (pl.col("px") - pl.col("px").median().over("root", "ddate")).abs() > SPIKE
    spike = ((((pl.col("px") - a).abs() > SPIKE) & ((pl.col("px") - b).abs() > SPIKE)) & others).fill_null(False) | ((a.is_null() & b.is_null()) & others)
    f = f.with_columns(spike.alias("spike"))
    note = {"layered_quarters_hidden": layered.height, "spikes_hidden": int(f["spike"].sum())}
    f = f.filter(~pl.col("spike")).drop("spike")
    wide = f.group_by("root", "ddate").agg(pl.len().alias("m")).filter(pl.col("m") >= MIN_MANAGERS).group_by("root").len().filter(pl.col("len") >= MIN_QUARTERS)
    f = f.join(wide.select("root"), on="root")
    return f, {**note, "borrowers": f["root"].n_unique(), "managers": f["firm"].n_unique(), "marks": f.height}


def names(sched: pl.DataFrame, roots: list[str]) -> dict[str, str]:
    g = sched.filter(pl.col("root").is_in(roots)).group_by("root").agg(pl.col("raw_ident").unique().sort())
    return {r: NAMES.get(r) or display_name(r, i) for r, i in g.iter_rows()}


def payload(f: pl.DataFrame, names_: dict[str, str], note: dict, asof: date) -> dict:
    days = sorted(f["ddate"].unique())
    at = {d: i for i, d in enumerate(days)}
    firms = sorted(f["firm"].unique())
    fi = {n: i for i, n in enumerate(firms)}
    out = []
    for (r,), g in f.sort("root", "firm", "ddate").group_by(["root"], maintain_order=True):
        out.append({"n": names_[r], "s": [[fi[fm], [[at[t], round(px, 1), round(par / 1e6, 1), cik, adsh] for t, px, par, cik, adsh in h.select("ddate", "px", "par", "cik", "adsh").iter_rows()]]
                                          for (fm,), h in g.group_by(["firm"], maintain_order=True)]})
    return {"asof": str(asof), "days": [str(d) for d in days], "firms": firms, "note": note, "b": out}


def story_svg(f: pl.DataFrame, root: str, until: date, high: str, low: str, title: str, sub: str, dark: bool) -> str:
    """Static chart for the README: two managers named, the others in grey."""
    c = {"bg": "#191919", "ink": "#efefef", "mut": "#a3a3a3", "line": "#343434", "rest": "#6f6f6f", high: "#e76624", low: "#338ced"} if dark else {
        "bg": "#ffffff", "ink": "#191919", "mut": "#666666", "line": "#e4e4e4", "rest": "#b0b0b0", high: "#f47230", low: "#257de0"}
    d = f.filter((pl.col("root") == root) & (pl.col("ddate") <= until))
    days = sorted(d["ddate"].unique())
    x = lambda t: 56 + 700 * days.index(t) / (len(days) - 1)
    y = lambda v: 112 + 300 * (102 - v) / 62
    s = [f'<rect width="920" height="460" rx="6" fill="{c["bg"]}"/><text x="24" y="42" font-size="25" font-weight="700" fill="{c["ink"]}">{title}</text><text x="24" y="70" font-size="15" fill="{c["mut"]}">{sub}</text>']
    s += [f'<line x1="56" x2="756" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{c["line"]}"/><text x="46" y="{y(v) + 5:.1f}" text-anchor="end" font-size="14" fill="{c["mut"]}">{v}</text>' for v in (40, 60, 80, 100)]
    s += [f'<text x="{x(t):.1f}" y="436" text-anchor="middle" font-size="14" fill="{c["mut"]}">{t:%b %Y}</text>' for t in days if t.month in (6, 12)]
    for m in [*sorted(set(d["firm"]) - {high, low}), low, high]:
        g = d.filter(pl.col("firm") == m).sort("ddate")
        pts = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in g.select("ddate", "px").iter_rows())
        s.append(f'<polyline points="{pts}" fill="none" stroke="{c.get(m, c["rest"])}" stroke-width="{3 if m in (high, low) else 1.5}" stroke-linejoin="round" stroke-linecap="round"/>')
    for m, t, dx, dy in ((high, date(2023, 12, 31), 0, -14), (low, date(2023, 12, 31), 0, 28), (high, until, 14, -4), (low, until, 14, 18)):
        v = d.filter((pl.col("firm") == m) & (pl.col("ddate") == t))["px"][0]
        s.append(f'<circle cx="{x(t):.1f}" cy="{y(v):.1f}" r="6" fill="{c[m]}" stroke="{c["bg"]}" stroke-width="2"/><text x="{x(t) + dx:.1f}" y="{y(v) + dy:.1f}" text-anchor="{"start" if dx else "middle"}" font-size="16" font-weight="700" fill="{c["ink"]}">{m} {v:.0f}</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 460" role="img" aria-label="{title}. {sub}" font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">{"".join(s)}</svg>\n'
