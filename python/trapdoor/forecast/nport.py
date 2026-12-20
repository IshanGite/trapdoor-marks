"""Monthly total returns of index funds, from the funds' own Form N-PORT filings.

Item B.5 gives each share class's return for the three months of the quarter, on net asset value. The filings are public
records, so the returns can be kept in this repository. They arrive about 60 days after a fund's quarter ends, which is
fine for looking back and too late for a forecast made in January.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import polars as pl

SERIES = {"BKLN": ("S000031053", "C000096299"), "IGV": ("S000004355", "C000012085")}   # SEC series and share-class ids
LISTING = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={}&type=NPORT-P&count=100&output=atom"


def parse(xml: str, class_id: str) -> list[tuple[date, float]]:
    """(month end, return) for the three months ending on the report date, oldest first."""
    root = ET.fromstring(xml)
    find = lambda name: [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == name]
    end = date.fromisoformat(find("repPdDate")[0].text)
    r = next(e for e in find("monthlyTotReturn") if e.get("classId") == class_id)
    months = pl.DataFrame({"d": [end] * 3, "k": ["-2mo", "-1mo", "0mo"]}).select(pl.col("d").dt.month_start().dt.offset_by(pl.col("k")).dt.month_end())["d"]
    return [(m, float(r.get(f"rtn{i}")) / 100) for i, m in enumerate(months, 1)]


def fetch(client, since: date) -> pl.DataFrame:
    """ticker, month, ret, accession. The earliest filing for a month wins."""
    rows = []
    for ticker, (series, cls) in SERIES.items():
        links = re.findall(r"<filing-href>([^<]+)/([^/<]+)-index\.html?</filing-href>", client.get_text(LISTING.format(series)))
        for base, acc in links:
            got = parse(client.get_text(f"{base}/primary_doc.xml"), cls)
            rows += [(ticker, m, r, acc) for m, r in got]
            if got[0][0] <= since:
                break
    return pl.DataFrame(rows, schema=["ticker", "month", "ret", "accession"], orient="row").filter(pl.col("month") > since).sort("ticker", "month", "accession").unique(["ticker", "month"], keep="first", maintain_order=True)


def load(path: Path, ticker: str) -> pl.DataFrame:
    return pl.read_csv(path, try_parse_dates=True).filter(pl.col("ticker") == ticker).select("month", "ret")
