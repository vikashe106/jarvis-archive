"""Merge the reviewed Mac ledger once, preserving both original byte streams.

Run python -m scripts.import_mac_ledger for a dry run. Add --append to write.
Pinning both reviewed inputs prevents importing unseen private records or
attaching a correction to a different revision of the historical ledger.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "baa4fbfc516759df2eeda6e62e43b231eed978ad56bb7590c4271f0465dc53db"
MAC = "6af631fc46baa18cf782babc2b67891efe0f08cfc6d231a10e375b70a63f43ae"
PRIVATE = re.compile(
    r"(?:/Users/|/home/|\\Users\\|\b(?:account_number|api_key|token|password|secret)\b|"
    r"\b\d{8,12}\b|[\w.+-]+@[\w.-]+\.\w+)", re.I
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(row: dict) -> bytes:
    return json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def normalize(row: dict) -> dict:
    """Preserve Mac fields for current readers and add the common search fields."""
    record = dict(row)
    if record.get("report"):
        record["report"] = re.split(r"[/\\]", str(record["report"]))[-1]
    missing = {}

    def clean(value, path):
        if isinstance(value, dict):
            return {k: clean(v, f"{path}/{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v, f"{path}/{i}") for i, v in enumerate(value)]
        if isinstance(value, float) and not math.isfinite(value):
            missing[path] = str(value)
            return None
        if isinstance(value, str) and PRIVATE.search(value):
            raise ValueError("private metadata cannot enter the shared ledger")
        return value

    record = clean(record, "")
    if missing:
        record["nonfinite_fields"] = missing
    record.setdefault("entry_type", "mac_study" if "hypothesis_id" in record else "mac_final_exam")
    record.setdefault("timestamp", record.get("ts"))
    record.setdefault("hypothesis", record.get("hypothesis_name") or record.get("signal"))
    return record


def corrections(lines: list[bytes]) -> list[dict]:
    """Reference the source records without changing a prior test or its verdict."""
    def ref(number):
        return {"line": number, "sha256": sha(lines[number - 1])}

    audit = json.loads(lines[55])
    return [
        {"entry_type": "correction_link", "link_id": "capital-48-corrects-45",
         "source": ref(48), "corrects": ref(45),
         "notes": "Entry 48 corrects the assumed data cost and derived break-even estimates in 45. Both are dated scenarios."},
        {"entry_type": "correction_link", "link_id": "universe-audit-56",
         "source": ref(56), "affected_trials": audit["results"]["affected_trials"],
         "notes": "Entry 56 flags split look-ahead in the historical liquid universe. Trial dependencies are provisional. No verdicts reissued. Retests require new registration."},
    ]


def plan(original: bytes, mac: bytes, *, base_hash=BASE, mac_hash=MAC) -> list[dict]:
    lines = original.splitlines(keepends=True)
    if sha(b"".join(lines[:58])) != base_hash or sha(mac) != mac_hash:
        raise ValueError("unreviewed ledger input")
    if not original.endswith(b"\n"):
        raise ValueError("incomplete ledger tail")
    existing = [json.loads(line) for line in lines]
    seen = {sha(encode(normalize({k: v for k, v in entry.items() if k != "origin"})))
            for entry in existing if "ts" in entry}
    pending = []
    for number, line in enumerate(mac.splitlines(), 1):
        record = normalize(json.loads(line))
        fingerprint = sha(encode(record))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        record["origin"] = {"ledger": "mac", "file_sha256": mac_hash, "line": number,
                            "line_sha256": sha(line), "record_sha256": fingerprint}
        pending.append(record)
    links = {entry.get("link_id") for entry in existing}
    for link in corrections(original.splitlines()):
        if link["link_id"] not in links:
            pending.append({**link, "timestamp": dt.datetime.now(dt.UTC).isoformat()})
    return pending


def preserve(folder: Path, name: str, content: bytes) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = folder / f"{name}-{sha(content)}.jsonl"
    if not target.exists():
        with target.open("xb") as handle:
            handle.write(content)
    if target.read_bytes() != content:
        raise ValueError("archive verification failed")


def merge(target: Path, source: Path, folder: Path, *, append=False) -> int:
    if target.samefile(source) or target.is_symlink():
        raise ValueError("source cannot be the destination")
    original, mac = target.read_bytes(), source.read_bytes()
    rows = plan(original, mac)
    if rows and append:
        payload = b"".join(encode(row) + b"\n" for row in rows)
        preserve(folder, "repo", original)
        preserve(folder, "mac", mac)
        if target.read_bytes() != original:
            raise RuntimeError("ledger changed during import")
        with target.open("ab") as handle:
            handle.write(payload)
        if target.read_bytes() != original + payload:
            raise RuntimeError("append verification failed")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    count = merge(ROOT / "research_ledger.jsonl", Path.home() / "research_ledger.jsonl",
                  ROOT / "data/research/ledger-import", append=args.append)
    print(f"{count} rows {'appended' if args.append else 'pending'}.")
