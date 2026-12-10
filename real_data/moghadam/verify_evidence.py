#!/usr/bin/env python3
"""Verify the public subset of frozen Moghadam evidence without the source archive."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

EXPECTED_FILES = {
    "FREEZE_MANIFEST.json",
    "candidate_correlations.csv",
    "exploration_mouse_effects.csv",
    "fold_scores.csv",
    "model_scores.csv",
    "nested_model_scores.csv",
    "summary.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def require_sha256(value: object, *, label: str) -> str:
    """Return a canonical SHA-256 string or reject malformed provenance."""

    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise RuntimeError(f"{label} is not a lowercase 64-hex SHA-256")
    return value


def verify_dataset_lock_provenance(
    summary: dict[str, object], manifest: dict[str, object]
) -> str:
    """Require the compact summary and manifest to bind the same lock file."""

    summary_sha = require_sha256(
        summary.get("dataset_lock_sha256"), label="summary dataset_lock_sha256"
    )
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise TypeError("manifest source is missing or malformed")
    manifest_sha = require_sha256(
        source.get("dataset_lock_sha256"), label="manifest dataset_lock_sha256"
    )
    if summary_sha != manifest_sha:
        raise RuntimeError("dataset lock SHA-256 differs between summary and manifest")
    return summary_sha


def main() -> int:
    evidence = Path(__file__).resolve().parent / "evidence"
    with (evidence / "SHA256SUMS.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    listed = {row["path"] for row in rows}
    if listed != EXPECTED_FILES:
        raise RuntimeError(
            f"evidence inventory drift: expected {sorted(EXPECTED_FILES)}, "
            f"observed {sorted(listed)}"
        )
    actual = {path.name for path in evidence.iterdir() if path.is_file()}
    if actual != EXPECTED_FILES | {"SHA256SUMS.csv"}:
        raise RuntimeError(f"unexpected evidence files: {sorted(actual)}")
    for row in rows:
        path = evidence / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"size mismatch: {path.name}")
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {path.name}")
    summary = json.loads((evidence / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (evidence / "FREEZE_MANIFEST.json").read_text(encoding="utf-8")
    )
    lock_hash = verify_dataset_lock_provenance(summary, manifest)
    if sha256(evidence.parent / "dataset_lock.json") != lock_hash:
        raise RuntimeError("dataset lock file differs from frozen provenance")
    if summary["mouse_count"] != manifest["cohort"]["mice"]:
        raise RuntimeError("mouse count differs between summary and manifest")
    if summary["session_count"] != manifest["cohort"]["sessions"]:
        raise RuntimeError("session count differs between summary and manifest")
    print(f"verified {len(rows)} compact Moghadam evidence files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
