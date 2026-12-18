"""Where the SEC publishes its BDC data sets (Inline XBRL Schedules of Investments).

Files are quarterly through 2025q4 and monthly from 2026_01 (named like 2026_10_bdc.zip).
Monthly files can overlap filings in other files, so downstream code dedupes by
accession number (``adsh``) rather than trusting file boundaries."""

from __future__ import annotations

import re

LISTING_URL = "https://www.sec.gov/data-research/sec-markets-data/bdc-data-sets"
SEC_ROOT = "https://www.sec.gov"

_HREF = re.compile(r'href="([^"]*?/((?:\d{4}q[1-4])|(?:\d{4}_(?:0[1-9]|1[0-2])))_bdc\.zip)"')


def discover(listing_html: str) -> dict[str, str]:
    """Map each file key ('2025q4', '2026_10') to its zip URL, read from the listing page.

    Links are discovered, not constructed: the SEC has moved these files before."""
    out: dict[str, str] = {}
    for url, key in _HREF.findall(listing_html):
        out[key] = url if url.startswith("http") else SEC_ROOT + url
    return out


def sort_key(key: str) -> tuple[int, int]:
    """Chronological order for both naming schemes."""
    if "q" in key:
        y, q = key.split("q")
        return int(y), int(q) * 3
    y, m = key.split("_")
    return int(y), int(m)
