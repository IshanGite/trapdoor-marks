"""Link the same borrower across lenders, then measure how differently they mark it.

Level of matching: BORROWER, not facility. The largest filers (Golub, Ares, Blackstone) do not tag
maturity in structured XBRL, so facility-level matching on maturity/spread is impossible for them.
Each lender's marks on a borrower's senior debt are pooled to one price (sum fair value / sum principal),
and dispersion is the spread of those prices across lenders. This is a coarser measure than the
same-facility gap in the PIMCO study and is reported as such.

Phase 1 (here): exact match on a normalised borrower key (high precision, lower recall).
Phase 2 (next): Fellegi-Sunter scoring over name-token similarity for the leftovers.
"""

from __future__ import annotations

import re

import polars as pl

from .panel import _FOOTNOTES

# Words that carry no identity: legal forms and the shell-company scaffolding PE deals add.
STOP = {
    "inc", "llc", "lp", "llp", "ltd", "limited", "corp", "corporation", "co", "company", "plc", "gmbh", "sarl", "sa", "ag", "bv",
    "holdings", "holding", "holdco", "topco", "midco", "bidco", "parent", "buyer", "borrower", "borrowerco", "intermediate",
    "acquisition", "acquisitions", "group", "the", "and", "of", "dba", "fka", "us", "usa", "international", "intl", "partners",
}
# Instrument words that mark where the borrower's name ends and the security description begins.
INSTRUMENT = re.compile(
    r"(?i)^(?:first|second|1st|2nd)[- ]lien|^senior|^subordinated|^unitranche|^one stop|^revolv|^delayed|^ddtl|^term loan|^unsecured|"
    r"^secured|^preferred|^common|^class [a-z0-9]|^series|^warrant|^member|^lp interest|^llc interest|^equity|^note|^mezzanine|^junior|^sofr|^lien"
)
_TEMPLATE = re.compile(r"non controlled|non affiliated|reference rate|maturity date|interest rate|investment type|debt investments|spread|portfolio company|first lien debt")
_PAREN_ALIAS = re.compile(r"\((?:fka|dba|f/k/a|d/b/a)[^)]*\)", re.I)


def borrower_part(ident: str) -> str:
    """The borrower portion of an identifier. Formats seen: 'Borrower, First lien senior secured loan 2',
    'Borrower' (name only), 'Sector-Borrower-First lien-SOFR(M)'."""
    s = re.sub(_FOOTNOTES, "", ident).strip()
    if " - " in s and "," not in s.split(" - ")[0]:           # 'BCRED Emerald JV LP - LP Interest'
        s = s.split(" - ")[0]
    parts = s.split(", ")
    keep = [parts[0]]
    for seg in parts[1:]:
        if INSTRUMENT.match(seg.strip()):
            break
        keep.append(seg)                                       # 'A, Inc.' / 'A and B' co-borrowers keep going
    return ", ".join(keep)


def borrower_key(ident: str) -> str | None:
    s = borrower_part(ident)
    s = _PAREN_ALIAS.sub(" ", s.lower()) if "(" in s else s.lower()
    s = re.sub(r"\s+\d+$", "", s)
    s = re.sub(r"[^a-z0-9& ]+", " ", s).replace("&", " and ")
    toks = [t for t in s.split() if t not in STOP]
    key = " ".join(toks)
    if len(key) < 3 or len(toks) > 8 or _TEMPLATE.search(key):
        return None   # some filers put the whole schedule row in the identifier; no borrower name can be recovered
    return key


# Deal-shell words. Stripping them is what lets "Plasma Buyer LLC" and "Plasma Buyer, LLC" meet, but it also merges
# different companies that share a first word: the review set (evals/marks_pairs_v1.csv) found every false match
# came from this ("Maverick Acquisition, Inc." vs "Maverick Bidco Inc.", "Astra Bidco" vs "Astra Acquisition").
SHELL = {"acquisition", "acquisitions", "acquisitionco", "bidco", "buyer", "holdco", "topco", "midco", "parent", "parentco",
         "purchaser", "borrower", "intermediate", "newco", "merger"}


def shell_signature(ident: str) -> str:
    """The deal-shell words in the borrower part, sorted: 'Maverick Bidco Inc.' -> 'bidco'."""
    toks = re.sub(r"[^a-z0-9 ]+", " ", _PAREN_ALIAS.sub(" ", borrower_part(ident)).lower()).split()
    return " ".join(sorted({t for t in toks if t in SHELL}))


def split_ambiguous_keys(d: pl.DataFrame) -> pl.DataFrame:
    """A key reached from two or more DIFFERENT shell signatures ('maverick' <- 'acquisition' and 'bidco') is
    ambiguous: match on key + signature instead. Precision over recall: this also splits true same-family pairs
    such as 'Zarya Holdco' / 'Zarya Intermediate'."""
    sig = d.select("ident").unique().with_columns(pl.col("ident").map_elements(shell_signature, return_dtype=pl.String).alias("sig"))
    d = d.join(sig, on="ident")
    nsig = d.filter(pl.col("sig") != "").group_by("key").agg(pl.col("sig").n_unique().alias("nsig"))
    d = d.join(nsig, on="key", how="left").with_columns(
        pl.when(pl.col("nsig") > 1).then(pl.col("key") + " |" + pl.col("sig")).otherwise(pl.col("key")).alias("key"))
    return d.drop("nsig")


# The manager is approximated by the first word of the fund name, so sibling funds collapse
# ("GOLUB CAPITAL BDC 4" and "GOLUB CAPITAL DIRECT LENDING CORP" -> golub). Words that are only the first half of a
# two-word brand, or a fund-family name that differs from its manager, are aliased below.
# HEURISTIC: replace with the investment adviser from EDGAR (N-CEN / the 10-K cover) when that is ingested.
MANAGER_ALIASES = {
    "blue": "blue owl", "owl": "blue owl", "new": "new mountain", "stone": "stone point", "nuveen": "nuveen churchill",
    "morgan": "morgan stanley", "north": "morgan stanley", "sl": "morgan stanley", "lgam": "morgan stanley",
    "fs": "kkr", "kkr": "kkr", "venture": "wti", "wti": "wti", "t": "t rowe", "bain": "bain", "golub": "golub",
}


def manager_key(fund_name: str) -> str:
    toks = re.sub(r"[^a-z0-9 ]+", " ", fund_name.lower()).split()
    first = toks[0] if toks else fund_name.lower()
    return MANAGER_ALIASES.get(first, first)


PAR_COST_BAND = (0.85, 1.2)
PRICE_BAND = (30, 105)   # senior loans are not marked above ~105; above that the par or the match is wrong
SPREAD_TOLERANCE = 0.01   # 100 bp: pooled spreads further apart than this are probably different borrowers

SENIOR_DEBT_EXCLUDED = {"equity", "second_lien", "subordinated", "unsecured"}


def debt_rows(loans: pl.DataFrame, firms: dict[int, str] | None = None) -> pl.DataFrame:
    """Row-level senior debt with borrower key and manager attached (the input to `lender_prices`)."""
    debt = loans.filter(
        (pl.col("principal") > 0) & (pl.col("fair_value") > 0)
        & (pl.col("spread").is_not_null() | pl.col("rate").is_not_null())
        & ~pl.col("facility_class").is_in(SENIOR_DEBT_EXCLUDED)
        # Par must agree with cost. Where it does not (par pooled with unfunded commitments or duplicate tranches),
        # FV/par is an artefact: it produced "prices" near 50 for loans every other lender marked near 100.
        & (pl.col("cost") > 0) & (pl.col("principal") / pl.col("cost")).is_between(*PAR_COST_BAND)
    )
    # map_elements runs the Python key function once per distinct ident, not per row
    idents = debt.select("ident").unique().with_columns(pl.col("ident").map_elements(borrower_key, return_dtype=pl.String).alias("key"))
    d = split_ambiguous_keys(debt.join(idents, on="ident").drop_nulls("key"))
    d = d.with_columns(pl.col("name").map_elements(manager_key, return_dtype=pl.String).alias("manager"))
    if firms:
        fm = pl.DataFrame({"cik": list(firms), "_firm": list(firms.values())}, schema={"cik": d.schema["cik"], "_firm": pl.String})
        d = d.join(fm, on="cik", how="left").with_columns(pl.coalesce("_firm", "manager").alias("manager")).drop("_firm")
    return d


def lender_prices(loans: pl.DataFrame, firms: dict[int, str] | None = None) -> pl.DataFrame:
    """One price per (manager, date, borrower): senior debt marks pooled by principal.

    `firms` maps BDC cik -> manager firm (from advisers.py, read from each BDC's filing). Without it, or for a cik
    it does not cover, the first-word-of-fund-name heuristic is used."""
    d = debt_rows(loans, firms)
    d = d.group_by(["ddate", "key", "manager"]).agg(
        pl.col("cik").n_unique().alias("funds"),
        pl.col("fair_value").sum().alias("fv"), pl.col("principal").sum().alias("par"), pl.len().alias("facilities"),
        (pl.col("spread") * pl.col("principal")).sum().alias("_sp_num"), pl.col("principal").filter(pl.col("spread").is_not_null()).sum().alias("_sp_den"),
        pl.col("ident").first().alias("example_ident"), pl.col("name").first().alias("example_fund"),
    )
    d = d.with_columns((pl.col("fv") / pl.col("par") * 100).alias("price"), (pl.col("_sp_num") / pl.col("_sp_den")).alias("spread")).drop("_sp_num", "_sp_den")
    d = d.filter(pl.col("price").is_between(*PRICE_BAND))
    # Same key, very different spread -> two companies sharing a stripped name ("Astra Bidco" vs "Astra Acquisition").
    # Two-lender groups cannot be judged against a median (each is within tolerance of it), so compare the range;
    # when it is too wide to tell which side is right, drop the group. Larger groups drop only the outliers.
    g = ["ddate", "key"]
    n = pl.col("spread").count().over(g)
    spread_range = pl.col("spread").max().over(g) - pl.col("spread").min().over(g)
    far_from_median = (pl.col("spread") - pl.col("spread").median().over(g)).abs() > SPREAD_TOLERANCE
    conflict = pl.when(n == 2).then(spread_range > SPREAD_TOLERANCE).otherwise(far_from_median & (n >= 3))
    return d.filter(~conflict.fill_null(False))


def dispersion(prices: pl.DataFrame, min_lenders: int = 2) -> pl.DataFrame:
    """Range of manager-level prices per borrower-date. `lenders` counts distinct MANAGERS, not funds."""
    return (
        prices.group_by(["ddate", "key"])
        .agg(pl.col("manager").n_unique().alias("lenders"), pl.col("price").min().alias("lo"), pl.col("price").max().alias("hi"),
             pl.col("price").median().alias("median"), pl.col("par").sum().alias("par_total"))
        .filter(pl.col("lenders") >= min_lenders)
        .with_columns((pl.col("hi") - pl.col("lo")).alias("range"))
    )
