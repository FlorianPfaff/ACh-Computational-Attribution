"""Dataset provenance and derived-output serialization."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset(data_root: Path, lock: dict[str, Any]) -> None:
    archive = data_root / str(lock["archive"]["path"])
    if not archive.is_file():
        raise FileNotFoundError(f"locked archive missing: {archive}")
    if archive.stat().st_size != int(lock["archive"]["size_bytes"]):
        raise RuntimeError("public archive size differs from the provenance lock")
    if sha256_file(archive) != str(lock["archive"]["sha256"]):
        raise RuntimeError("public archive checksum differs from the provenance lock")
    for session in lock["sessions"]:
        path = data_root / str(session["csv"])
        if not path.is_file():
            raise FileNotFoundError(f"locked session CSV missing: {path}")
        if sha256_file(path) != str(session["csv_sha256"]):
            raise RuntimeError(f"session checksum differs from lock: {session['csv']}")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
