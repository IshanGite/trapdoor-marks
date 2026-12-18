"""Who manages each BDC: the investment adviser, read from the BDC's own filing.

Why: cross-lender dispersion must compare different MANAGERS. Sibling funds of one manager share a valuation
committee and usually mark identically, so counting them as separate lenders inflates agreement. The first
word of the fund name is a poor guess ("Silver Capital Holdings" and "West Bay BDC" are Goldman Sachs funds;
"FS Energy & Power" is not KKR's), so we read the adviser from the filing text.

Method: for each BDC take its latest 10-K (else latest 10-Q) primary document, skip the hidden Inline XBRL
header, keep the first ~2 MB of visible text (Item 1 "Business" names the adviser on page one of a 10-K),
and extract entities defined as the adviser: 'X LLC (the "Adviser")', 'X is our investment adviser',
'externally managed by X'. The most frequent entity wins. Each result keeps the sentence it came from.
Then FIRMS maps the adviser entity to its parent firm. Funds with no extraction keep the name heuristic and
are marked source="name_heuristic".
"""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from pathlib import Path

import polars as pl

from .ingest import DATA

DOCS = DATA / "raw" / "docs"

_ENT = (r"((?:[A-Z0-9][A-Za-z0-9&.,'’\-/]*\s){1,9}?"
        r"(?:LLC|L\.L\.C\.|L\.P\.|LP|Inc\.|Inc|Ltd\.|Limited|Co\.|Corporation|Corp\.|Management|Advisors|Advisers))")
_THE = r"(?:the|our|its)\s*[\"“”]?"
PATTERNS = [
    _ENT + r",?\s*\(" + _THE + r"(?:Investment\s+)?Advis[eo]r[\"”]?\s*(?:or\s*[^)]{0,40})?\)",
    _ENT + r",?\s*(?:\([^)]{0,80}\)\s*)?(?:,\s*[^,]{0,90},\s*)?(?:is|serves as|acts as)\s+(?:our|the\s+Company[’']s|the\s+Fund[’']s|its)\s+investment\s+advis[eo]r",
    r"(?:externally|is|are)\s+managed\s+by\s+" + _ENT,
    _ENT + r",?\s*(?:our|the\s+Company[’']s|the\s+Fund[’']s)\s+investment\s+advis[eo]r",
    r"investment\s+advis[eo]r\s+(?:is|will be)\s+" + _ENT,
    r"[“\"](?:Investment\s+)?Advis[eo]r[”\"][^.]{0,60}?refers?\s+to\s+" + _ENT,
]
_JUNK = re.compile(r"(?i)^(?:the|our|we|each|such|this|an?|it|contents|securities act)\b|^(?:Investment )?Advis[eo]r\b")
_LEAD = re.compile(r"^(?:.*?\b(?:The Investment Adviser|Contents|Company,|\w+ \d{4},)\s+)")


def _visible_text(raw: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw)))


def fetch_excerpt(client, url: str, keep: int = 2 << 20) -> str:
    """Stream the document; drop everything up to the end of <ix:header> (hidden XBRL contexts, often >4 MB)."""
    buf, body, seen_header_end = "", "", False
    with client._open(url) as r:
        while chunk := r.read(1 << 20):
            s = chunk.decode("utf-8", "replace")
            if not seen_header_end:
                buf += s
                i = buf.find("</ix:header>")
                if i < 0:
                    if len(buf) > 60 << 20:          # no header at all: treat what we have as body
                        body, seen_header_end = buf, True
                    elif "<ix:header" not in buf and len(buf) > 1 << 20:
                        body, seen_header_end = buf, True
                    continue
                body, seen_header_end = buf[i:], True
            else:
                body += s
            if len(body) >= keep:
                break
    return _visible_text(body[:keep])


def extract(text: str) -> tuple[str | None, str | None, int]:
    """Most-cited adviser entity, the sentence it came from, and how many times it was cited."""
    cnt: Counter[str] = Counter()
    ev: dict[str, str] = {}
    for pat in PATTERNS:
        for m in re.finditer(pat, text):
            ent = _LEAD.sub("", re.sub(r"^(?:and|by|with|of)\s+", "", m.group(1).strip(" ,")))
            if _JUNK.search(ent) or len(ent) < 6:
                continue
            cnt[ent] += 1
            ev.setdefault(ent, text[max(0, m.start() - 60): m.end() + 40])
    if not cnt:
        return None, None, 0
    ent, n = cnt.most_common(1)[0]
    return ent, ev[ent], n


# Adviser entity -> parent firm. Ordered; first match wins. Every rule is keyed on the ADVISER's legal name as
# printed in the filing, never on the fund's name.
FIRMS: list[tuple[str, str]] = [
    (r"Goldman Sachs|GSAM", "Goldman Sachs"), (r"MS Capital Partners|Morgan Stanley|SL Investment Management|North Haven", "Morgan Stanley"),
    (r"Blue Owl|Owl Rock", "Blue Owl"), (r"FS/EIG", "FS/EIG"), (r"FS/KKR|KKR", "KKR"), (r"Ares", "Ares"),
    (r"Blackstone", "Blackstone"), (r"HPS", "HPS"), (r"Golub|GC Advisors|GC Investment", "Golub"),
    (r"Apollo|MidCap", "Apollo"), (r"OHA|Oak Hill|T\. Rowe", "OHA (T. Rowe Price)"), (r"Oaktree|Brookfield", "Oaktree"),
    (r"New Mountain", "New Mountain"), (r"Churchill|Nuveen", "Nuveen Churchill"), (r"Sixth Street|TSSP", "Sixth Street"),
    (r"Main Street|MSC Adviser", "Main Street"), (r"Carlyle", "Carlyle"), (r"Bain Capital|BCPC|BCSF", "Bain Capital"),
    (r"Barings", "Barings"), (r"BlackRock|Tennenbaum|TCP", "BlackRock"), (r"AB Private|AllianceBernstein", "AllianceBernstein"),
    (r"Twin Brook|Angelo|AGTB|TPG", "TPG Twin Brook"), (r"Antares", "Antares"), (r"Kayne", "Kayne Anderson"),
    (r"Monroe", "Monroe"), (r"Fidelity", "Fidelity"), (r"Franklin|Benefit Street|BSP", "Franklin BSP"),
    (r"TCW", "TCW"), (r"Stone Point", "Stone Point"), (r"Silver Point", "Silver Point"), (r"Prospect", "Prospect"),
    (r"PennantPark", "PennantPark"), (r"Crescent", "Crescent"), (r"Stellus", "Stellus"), (r"Gladstone", "Gladstone"),
    (r"Audax", "Audax"), (r"Investcorp|CM Investment", "Investcorp"), (r"Jefferies|JCP", "Jefferies"),
    (r"PGIM|Prudential", "PGIM"), (r"Onex", "Onex"), (r"Varagon", "Varagon"), (r"Vista", "Vista"),
    (r"Fortress", "Fortress"), (r"Kennedy Lewis", "Kennedy Lewis"), (r"SLR|Solar Capital", "SLR"),
    (r"Eagle Point", "Eagle Point"), (r"Trinity", "Trinity"), (r"TriplePoint", "TriplePoint"), (r"Westech|WTI|Western Technology", "WTI"),
    (r"Carlyle", "Carlyle"), (r"StepStone", "StepStone"), (r"Manulife|John Hancock", "Manulife"),
    (r"First Eagle", "First Eagle"), (r"KA Credit", "Kayne Anderson"), (r"CSL", "Carlyle"), (r"MC Advisors", "Monroe"),
    (r"VCC Advisors", "Varagon"), (r"FPLF", "Fortress"), (r"Sierra Crest|BC Partners", "BC Partners"), (r"Comvest", "Comvest"),
    (r"Lord Abbett", "Lord Abbett"), (r"Muzinich", "Muzinich"), (r"Hercules", "Hercules"), (r"Palmer Square", "Palmer Square"), (r"Capitala|Logan Ridge|Mount Logan", "Mount Logan"),
]


def _bare(name: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", name.lower())
    return " ".join(t for t in s.split() if t not in {"inc", "llc", "l", "p", "lp", "corp", "corporation", "co", "ltd", "the"})


def firm_of(adviser: str | None, flags: int = 0) -> str | None:
    if not adviser:
        return None
    for pat, firm in FIRMS:
        if re.search(r"\b(?:" + pat + r")", adviser, flags):
            return firm
    return None


def latest_docs(panel_glob: str) -> pl.DataFrame:
    p = pl.scan_parquet(panel_glob).select("cik", "name", "form", "filed", "inlineurl").unique().collect()
    p = p.with_columns(is_10k=pl.col("form").str.starts_with("10-K")).sort(["is_10k", "filed"])
    return p.group_by("cik").last().with_columns(
        url=pl.lit("https://www.sec.gov") + pl.col("inlineurl").str.split("doc=").list.last())


def build(panel_glob: str, client, out: Path) -> pl.DataFrame:
    """Fetch (cached under data/raw/docs) and extract one adviser per BDC."""
    DOCS.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in latest_docs(panel_glob).iter_rows(named=True):
        cache = DOCS / f"{r['cik']}.txt"
        if not cache.exists():
            try:
                cache.write_text(fetch_excerpt(client, r["url"]))
            except Exception as e:  # one bad document must not stop the run; it is recorded
                rows.append({**_row(r), "adviser": None, "evidence": f"fetch failed: {e}", "cites": 0})
                continue
        ent, ev, n = extract(cache.read_text())
        rows.append({**_row(r), "adviser": ent, "evidence": ev, "cites": n})
    df = resolve(pl.DataFrame(rows))
    df.write_parquet(out)
    return df


def resolve(df: pl.DataFrame) -> pl.DataFrame:
    """firm + where it came from: 'filing' (adviser entity -> FIRMS), 'filing_entity' (adviser entity, no parent rule;
    the entity itself is the firm), 'fund_name' (no adviser found; FIRMS rules on the fund's name), 'name_heuristic'."""
    from .match import manager_key
    out = []
    for r in df.iter_rows(named=True):
        adv = r["adviser"]
        if adv and _bare(adv) == _bare(r["fund"]):
            adv = None                                   # picked up the BDC's own name
        if (f := firm_of(adv)):
            firm, src = f, "filing"
        elif adv:
            firm, src = re.sub(r",?\s*(?:LLC|L\.L\.C\.|L\.P\.|LP|Inc\.?|Ltd\.|Limited|Corp\.?|Corporation)$", "", adv).strip(), "filing_entity"
        elif (f := firm_of(r["fund"], flags=re.I)):
            firm, src = f, "fund_name"
        else:
            firm, src = manager_key(r["fund"]), "name_heuristic"
        out.append({**r, "adviser": adv, "firm": firm, "firm_source": src})
    return pl.DataFrame(out)


def _row(r: dict) -> dict:
    return {"cik": r["cik"], "fund": r["name"], "form": r["form"], "filed": r["filed"], "url": r["url"]}


def overrides(path: Path) -> dict[int, str]:
    """Reviewed corrections: {cik: firm}, each with a source URL in the JSON file."""
    if not path.exists():
        return {}
    return {int(k): v["firm"] for k, v in json.loads(path.read_text()).items()}
