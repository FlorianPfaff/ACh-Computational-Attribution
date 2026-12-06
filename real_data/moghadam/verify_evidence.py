#!/usr/bin/env python3
"""Verify the public subset of frozen Moghadam evidence without the source archive."""

from __future__ import annotations

import csv
import hashlib
import json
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
    if summary["mouse_count"] != manifest["cohort"]["mice"]:
        raise RuntimeError("mouse count differs between summary and manifest")
    if summary["session_count"] != manifest["cohort"]["sessions"]:
        raise RuntimeError("session count differs between summary and manifest")
    print(f"verified {len(rows)} compact Moghadam evidence files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
