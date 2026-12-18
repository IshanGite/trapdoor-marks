"""Download the pinned BDC data sets, verify their SHA-256, and extract what MARKS needs.

``data/raw/bdc/manifest.jsonl`` is the pin list and is tracked in git. Only files named there are fetched, and a
file whose hash differs from its pin is rejected. Taking newer SEC releases is a deliberate act (edit the manifest
and the data cutoff in cli.py), because newer data can contain outcomes of the registered forward test.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from .._shared.sec import SecClient, sha256_file

DATA = Path(__file__).resolve().parents[3] / "data"
RAW = DATA / "raw" / "bdc"
NEEDED = ("num.tsv", "txt.tsv", "sub.tsv")


class PinMismatch(RuntimeError):
    pass


def manifest(raw: Path = RAW) -> dict[str, dict]:
    """key -> pin. If a key appears twice the FIRST entry wins: a later line cannot silently replace a pin."""
    p = raw / "manifest.jsonl"
    out: dict[str, dict] = {}
    for line in p.read_text().splitlines() if p.exists() else []:
        if line.strip():
            d = json.loads(line)
            out.setdefault(d["key"], d)
    return out


def fetch(keys: list[str] | None = None, client: SecClient | None = None, raw: Path = RAW) -> list[Path]:
    pins = manifest(raw)
    if not pins:
        raise FileNotFoundError(f"no manifest at {raw / 'manifest.jsonl'}")
    wanted = list(keys or pins)
    unknown = [k for k in wanted if k not in pins]
    if unknown:
        raise KeyError(f"not pinned in the manifest: {unknown}")
    paths = []
    for key in wanted:
        pin, dest = pins[key], raw / f"{key}.zip"
        if dest.exists():
            if sha256_file(dest) != pin["sha256"]:
                raise PinMismatch(f"{dest.name} on disk does not match its pinned SHA-256")
        else:
            client = client or SecClient()
            candidate = raw / f"{key}.candidate"
            got = client.download(pin["url"], candidate)
            if got.sha256 != pin["sha256"]:
                candidate.unlink(missing_ok=True)
                raise PinMismatch(f"{key}: the SEC now serves a different file than the one pinned ({got.sha256[:12]} != {pin['sha256'][:12]})")
            candidate.replace(dest)
        paths.append(dest)
    return paths


def extract(zip_path: Path, out_dir: Path) -> Path:
    """Extract only the tables MARKS reads. The zip layout has them under datasets/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names = {Path(n).name: n for n in z.namelist()}
        for need in NEEDED:
            if need not in names:
                raise FileNotFoundError(f"{need} not in {zip_path.name}; has {sorted(names)}")
            with z.open(names[need]) as src, open(out_dir / need, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
    return out_dir
