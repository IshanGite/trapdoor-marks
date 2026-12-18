"""One row per (BDC, borrower, quarter-end), followed through time, with the forward outcome attached.

Differences from the M1 tables, each aimed at loans that were being lost:
- A filing need not reconcile in total to be used. A price is fair value / par, so a double-counted row cannot move it
  much. `gated` records whether the filing passed, for sensitivity checks.
- Borrower names are linked within one BDC over time ("pluralsight application software" -> "pluralsight").
- The outcome side does not require an interest rate: non-accrual loans often stop reporting one.
- "The borrower left a filed schedule" (exit) is kept apart from "the BDC filed nothing" (censored).
"""

from __future__ import annotations

import re
from datetime import date

import polars as pl

from ..marks import match, repair
from ..marks.panel import facility_class

LAST_OPEN_START = date(2025, 12, 31)   # starts from 2026-03-31 belong to registered tests and forecasts
LAST_OPEN_DATE = date(2026, 6, 30)
AT_RISK = 95.0
DROP = 5.0
CONFIRM = 3.0   # fair value / cost must fall too, so a par-reporting artefact is not an event
OUTCOME_BAND = (0.7, 2.0)
# CLO tranches are securities priced off a pool, not loans to a borrower.
STRUCTURED = r"(?i)\bCLOs?\b|collater[a-z]* loan obligation|collateralized debt obligation|structured finance"

_NOISE = re.compile(
    r"\b(?:delayed draw(?: term)?(?: loans?)?|(?:incremental )?term loans?(?: [a-e])?|first lien|second lien|senior secured(?: loans?)?|"
    r"revolv(?:er|ing)(?: credit)?(?: facility| loans?| line)?|unitranche|one stop|due(?: \d+)*|l l c|s a r l|a r l|l p|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december) \d+|\d{1,2} \d{1,2} \d{4})\b")


def root(key: str) -> str:
    """Borrower key without instrument words and dates. Falls back to the key if nothing is left."""
    out = " ".join(_NOISE.sub(" ", key).split())
    return out if len(out) >= 3 else key


def link_names(seen: dict[str, set[date]]) -> dict[str, str]:
    """Within ONE BDC, map each name to a canonical one. `seen` is name -> dates on which it appears.

    A longer name joins a shorter one that is its leading words, only if the two are never on the same schedule:
    two names present together are two borrowers. One-word roots must be at least 6 letters."""
    canon = {n: n for n in seen}
    dates = {n: set(d) for n, d in seen.items()}
    for long in sorted(seen, key=lambda n: (len(n.split()), n)):
        toks = long.split()
        for cut in range(len(toks) - 1, 0, -1):
            short = " ".join(toks[:cut])
            if short not in seen or (cut == 1 and len(short) < 6):
                continue
            head = canon[short]
            if dates[head].isdisjoint(dates[long]):
                canon[long] = head
                dates[head] |= dates[long]
            break
    return canon


def qend(col: pl.Expr, q: int) -> pl.Expr:
    return col.dt.offset_by(f"{3 * q}mo").dt.month_end()


def schedules(panel: pl.DataFrame, quality: pl.DataFrame, cutoff: date, row_keys: bool = True) -> pl.DataFrame:
    """Loan rows of the first filing for each BDC and quarter-end (own period only, never a later comparative).

    `row_keys=False` keeps only names that can be compared across BDCs."""
    d = panel.filter(pl.col("is_loan_row") & (pl.col("ddate") == pl.col("period")) & (pl.col("ddate") <= cutoff)
                     & pl.col("ddate").dt.month().is_in([3, 6, 9, 12]) & (pl.col("ddate") == pl.col("ddate").dt.month_end()))
    d = d.unique(["adsh", "ddate", "ident"], keep="first", maintain_order=True)
    first = (d.select("cik", "ddate", "filed", "adsh").unique().sort("cik", "ddate", "filed", "adsh")
             .unique(["cik", "ddate"], keep="first", maintain_order=True).select("cik", "ddate", "adsh"))
    ok = quality.filter(pl.col("status") == "ok").select("adsh", "ddate").unique().with_columns(pl.lit(True).alias("gated"))
    d = d.join(first, on=["cik", "ddate", "adsh"]).join(ok, on=["adsh", "ddate"], how="left").with_columns(pl.col("gated").fill_null(False))
    d = d.filter(~pl.col("ident").str.contains(STRUCTURED))
    d = repair.fix_idents(repair.fix_spreads(d.with_columns(pl.col("ident").alias("raw_ident"))))
    names = d.select("ident").unique().with_columns(pl.col("ident").map_elements(_root_of if row_keys else _shared_root_of, return_dtype=pl.String).alias("root"))
    parsed = d.join(names, on="ident").drop_nulls("root")
    fallback = pl.col("ident").is_in([i for i in names["ident"].to_list() if match.borrower_key(i) is None])
    parsed = parsed.filter(~(fallback & (pl.len().over("cik", "ddate", "root") > HEADING_ROWS)))
    return parsed.with_columns(facility_class(pl.col("ident")).alias("facility_class"))


HEADING_ROWS = 12   # a row_key shared by more rows than this in one filing is a heading the parser did not know, not a borrower
# For filers that put the whole schedule row in the identifier: drop the headings in front, cut where the loan terms start.
_BEFORE_NAME = re.compile(r"(?i)^(?:.*\bissuer name\s+|(?:inv in )?\w+ (?:ptfl|prtfl) (?:cmp|comp) (?:invs (?:.*?\blien\b.*?\binvestments\b\s+)?|\w+\s+)|(?:portco\.? )?(?:nc/?na|c/?na) inv(?:estments)?\.? (?:1st|2nd) lien/(?:sl|secured loans) )")
# "Investment Debt Investments 135.07% United States 128.70% 1st Lien 122.20% Name Industry ...": drop up to the last heading percentage.
_PCT_HEADINGS = re.compile(r"(?i)^(?:investments? )?(?:debt )?investments?[\s\-]*\d+(?:\.\d+)?%(?:[\s\-]*[a-z0-9/\-\. ]{0,50}?(?:\(\d+\))?[\s\-]*\d+(?:\.\d+)?%)*[\s\-]*")
_HEADINGS = re.compile(r"^.*\d\.\d%[\s\-]+(?=.*\bIndustry\b)")
_HEADINGS = re.compile(r"(?i)^(?:(?:investments(?=non)|investments?|non[- ]?controlled|non[- ]?affiliated?|affiliated?|controlled|portfolio company|debt|securities|united states)\b[\s/\-–—:,]*)+")
_TERMS = re.compile(r"(?i)\s*(?:\||\b(?:industry|type of investment|(?:investment )?(?:first|second|1st|2nd)[- ]lien|senior secured|secured loan|unitranche|"
                    r"subordinated|reference rate|interest rate|investment date|investment type|instrument|type(?= (?:term|delayed|revolv|first))|acquisition(?= \d)|maturity)\b|- (?:un)?funded\b)")


def row_key(ident: str) -> str | None:
    """A key for a schedule row, or None. It may keep the industry heading in front of the name, so it follows a loan
    within one BDC but does not match the same borrower across BDCs."""
    s = _HEADINGS.sub("", _PCT_HEADINGS.sub("", _BEFORE_NAME.sub("", ident)))
    cut = _TERMS.search(s)
    if not cut or "portfolio companies" in s[:cut.start()].lower():   # a section heading, not a name
        return None
    toks = [t for t in re.sub(r"[^a-z0-9]+", " ", s[:cut.start()].lower()).split() if t not in match.STOP]
    key = " ".join(toks)
    return key if len(key) >= 3 and len(toks) <= 16 else None


def _shared_root_of(ident: str) -> str | None:
    k = match.borrower_key(ident)
    return root(k) if k else None


def _root_of(ident: str) -> str | None:
    k = match.borrower_key(ident) or row_key(ident)
    return root(k) if k else None


def link(d: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for (cik,), g in d.select("cik", "root", "ddate").unique().group_by(["cik"]):
        seen: dict[str, set[date]] = {}
        for r, t in g.select("root", "ddate").iter_rows():
            seen.setdefault(r, set()).add(t)
        rows += [(cik, a, b) for a, b in link_names(seen).items()]
    m = pl.DataFrame(rows, schema={"cik": pl.Int64, "root": pl.String, "borrower": pl.String}, orient="row")
    return d.join(m, on=["cik", "root"])


def price(d: pl.DataFrame, band: tuple[float, float], need_rate: bool) -> pl.DataFrame:
    """Pool one BDC's senior debt in one borrower to a single price."""
    r = d.filter((pl.col("principal") > 0) & (pl.col("fair_value") >= 0) & (pl.col("cost") > 0)
                 & ~pl.col("facility_class").is_in(match.SENIOR_DEBT_EXCLUDED) & (pl.col("principal") / pl.col("cost")).is_between(*band))
    if need_rate:
        r = r.filter((pl.col("spread").is_not_null() | pl.col("rate").is_not_null()) & (pl.col("fair_value") > 0))
    w = pl.col("principal").filter(pl.col("spread").is_not_null()).sum()
    g = r.group_by("cik", "borrower", "ddate").agg(
        pl.col("name").first(), pl.col("root").first(), pl.col("gated").first(), pl.col("filed").first(),
        pl.col("fair_value").sum().alias("fv"), pl.col("principal").sum().alias("par"), pl.col("cost").sum().alias("cost"),
        ((pl.col("spread") * pl.col("principal")).sum() / w).fill_nan(None).alias("spread"),
        (pl.col("pik_rate").fill_null(0) > 0).any().alias("pik"))
    return g.with_columns((pl.col("fv") / pl.col("par") * 100).alias("px"), (pl.col("fv") / pl.col("cost") * 100).alias("fc")).filter(pl.col("px") <= 105)


def features(pos: pl.DataFrame) -> pl.DataFrame:
    """Everything here is in the schedule at t or an earlier one."""
    prev = pos.select("cik", "borrower", qend(pl.col("ddate"), 1).alias("ddate"), pl.col("px").alias("px_prev"))
    return pos.join(prev, on=["cik", "borrower", "ddate"], how="left").with_columns(
        (pl.col("px") - pl.col("px_prev")).alias("chg"), (pl.col("fc") - 100).clip(-10, 5).alias("vs_cost"))


def outcomes(start: pl.DataFrame, later: pl.DataFrame, present: pl.DataFrame, filed: pl.DataFrame, h: int) -> pl.DataFrame:
    """Attach `state` over the next h quarter-ends: markdown, held, exit, or censored.

    markdown: at any quarter-end the price is 5+ points below the start and fair value / cost has fallen 3+ points.
    exit: gone from a schedule the BDC did file, with no markdown seen first. Mostly repayments.
    censored: the last quarter-end cannot be judged, because nothing was filed or the row has no usable price."""
    k = ["cik", "borrower", "ddate"]
    out = start
    for j in range(1, h + 1):
        t = [pl.col("ddate").alias("_t")]
        out = out.with_columns(qend(pl.col("ddate"), j).alias("_t"))
        out = out.join(later.select("cik", "borrower", *t, pl.col("px").alias(f"p{j}"), pl.col("fc").alias(f"f{j}")), on=["cik", "borrower", "_t"], how="left")
        out = out.join(present.select("cik", "borrower", *t, pl.lit(True).alias(f"in{j}")), on=["cik", "borrower", "_t"], how="left")
        out = out.join(filed.select("cik", *t, pl.lit(True).alias(f"b{j}")), on=["cik", "_t"], how="left").drop("_t")
    hit = [((pl.col("px") - pl.col(f"p{j}") >= DROP) & (pl.col("fc") - pl.col(f"f{j}") >= CONFIRM)).fill_null(False) for j in range(1, h + 1)]
    raw = [(pl.col("px") - pl.col(f"p{j}") >= DROP).fill_null(False) for j in range(1, h + 1)]
    out = out.with_columns(
        pl.when(pl.any_horizontal(hit)).then(pl.lit("markdown")).when(pl.col(f"p{h}").is_not_null()).then(pl.lit("held"))
        .when(pl.col(f"b{h}").is_not_null() & pl.col(f"in{h}").is_null()).then(pl.lit("exit")).otherwise(pl.lit("censored")).alias("state"),
        (pl.any_horizontal(raw) & ~pl.any_horizontal(hit)).alias("unconfirmed"))
    return out.drop([c for c in out.columns if re.fullmatch(r"(?:p|f|in|b)\d", c)]).sort(k)


def build(panel: pl.DataFrame, quality: pl.DataFrame, h: int, last_start: date = LAST_OPEN_START, cutoff: date = LAST_OPEN_DATE) -> pl.DataFrame:
    if last_start > LAST_OPEN_START or cutoff > LAST_OPEN_DATE:
        raise ValueError("later dates hold outcomes reserved for registered tests")
    d = link(schedules(panel, quality, cutoff))
    pos = features(price(d, match.PAR_COST_BAND, need_rate=True))
    start = pos.filter((pl.col("px") >= AT_RISK) & (pl.col("ddate") <= last_start) & (qend(pl.col("ddate"), h) <= cutoff))
    return outcomes(start, price(d, OUTCOME_BAND, need_rate=False), d.select("cik", "borrower", "ddate").unique(), d.select("cik", "ddate").unique(), h)
