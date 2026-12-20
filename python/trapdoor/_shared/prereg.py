"""Pre-registration: a result is confirmatory only if its exact spec AND exact code are in
an append-only, hash-chained registry.

* ``spec digest`` = SHA-256 over the canonical spec plus the SHA-256 of every source
  file the spec names. Editing a parameter, a comment in the spec, or one byte of the
  signal's code produces a new digest, which must be registered (as a new trial)
  before it can trade.
* The registry is a JSONL hash chain: each entry commits to the previous one, so any
  edit, deletion or reordering of history is detected by ``verify()``.
* ``trial_count()`` is the number of distinct registered digests: the exact "number
  of things tried" that the deflated Sharpe ratio needs.

A hash chain shows the entries are consistent with each other. It does not prove when they were written: for
that the head hash has to be published somewhere public and third-party timestamped.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

SPEC_DIR = Path(__file__).parent / "specs"
GENESIS = "0" * 64


class UnregisteredSignal(RuntimeError):
    pass


class RegistryTampered(RuntimeError):
    pass


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_spec(spec_id: str, spec_dir: Path = SPEC_DIR) -> dict:
    path = spec_dir / f"{spec_id}.yaml"
    spec = yaml.safe_load(path.read_text())
    if spec.get("id") != spec_id:
        raise ValueError(f"{path}: id field {spec.get('id')!r} does not match file name")
    for key in ("id", "version", "status", "hypothesis", "source", "code", "parameters", "analysis_plan", "kill_criteria"):
        if key not in spec:
            raise ValueError(f"{path}: missing required field {key!r}")
    if spec["status"] not in ("confirmatory", "exploratory"):
        raise ValueError(f"{path}: status must be confirmatory or exploratory")
    return spec


def code_digests(spec: dict) -> dict[str, str]:
    out = {}
    for module in spec["code"]["modules"]:
        found = importlib.util.find_spec(module)
        if found is None or found.origin is None:
            raise UnregisteredSignal(f"spec names module {module!r}, which cannot be found")
        out[module] = sha256(Path(found.origin).read_bytes())
    return out


def spec_digest(spec: dict) -> tuple[str, dict[str, str]]:
    code = code_digests(spec)
    return sha256(canonical({"spec": spec, "code": code})), code


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def verify(self) -> list[dict]:
        """Check the whole chain. Raises RegistryTampered on any inconsistency."""
        entries = self.entries()
        prev = GENESIS
        for i, e in enumerate(entries):
            body = {k: v for k, v in e.items() if k != "entry_hash"}
            if e.get("seq") != i:
                raise RegistryTampered(f"entry {i}: sequence number {e.get('seq')} (expected {i})")
            if e.get("prev_hash") != prev:
                raise RegistryTampered(f"entry {i}: prev_hash does not match entry {i - 1}")
            if sha256(canonical(body)) != e.get("entry_hash"):
                raise RegistryTampered(f"entry {i}: contents do not match entry_hash")
            prev = e["entry_hash"]
        return entries

    def head(self) -> str:
        entries = self.verify()
        return entries[-1]["entry_hash"] if entries else GENESIS

    def register(self, spec_id: str, note: str = "", spec_dir: Path = SPEC_DIR) -> dict:
        spec = load_spec(spec_id, spec_dir)
        digest, code = spec_digest(spec)
        entries = self.verify()
        for e in entries:
            if e["spec_digest"] == digest:
                return e  # already registered; registration is idempotent
        body = {
            "seq": len(entries),
            "spec_id": spec_id,
            "version": spec["version"],
            "status": spec["status"],
            "spec_digest": digest,
            "code": code,
            "spec": spec,
            "note": note,
            "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prev_hash": entries[-1]["entry_hash"] if entries else GENESIS,
        }
        entry = {**body, "entry_hash": sha256(canonical(body))}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry

    def is_registered(self, digest: str) -> bool:
        return any(e["spec_digest"] == digest for e in self.verify())

    def trial_count(self, spec_id: str | None = None) -> int:
        return len({e["spec_digest"] for e in self.verify() if spec_id is None or e["spec_id"] == spec_id})


def require_registered(spec_id: str, registry: Registry, spec_dir: Path = SPEC_DIR) -> dict:
    """Return the spec if its current digest (spec + code) is registered; else raise."""
    spec = load_spec(spec_id, spec_dir)
    digest, _ = spec_digest(spec)
    if not registry.is_registered(digest):
        raise UnregisteredSignal(
            f"{spec_id} (digest {digest[:12]}…) is not in the registry. The spec or its code changed since "
            f"registration; register the new version (it counts as a new trial) before trading it."
        )
    return spec
