#!/usr/bin/env python3
"""Build a privacy-preserving inventory of the public Moghadam et al. data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

DATASET_REPOSITORY = "dannenberglab/Cholinergic-dynamics-in-spatial-exploration"
DATASET_COMMIT = "f95103f1788d16bd0da75a025198fb8d2bf59814"
DRIVE_FOLDER_ID = "18T0fauK5NCW8tmDSH5MeuCqPMyT83Bnn"


@dataclass(frozen=True)
class FileRecord:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class ColumnRecord:
    name: str
    inferred_dtype: str
    non_missing: int
    missing: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    unique_sample_count: int


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def relative_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            yield path


def read_text_if_present(directory: Path, names: tuple[str, ...]) -> dict[str, Any]:
    for name in names:
        path = directory / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            return {
                "path": name,
                "lines": [line.strip() for line in text.splitlines()],
            }
    return {"path": None, "lines": []}


def csv_summary(path: Path, chunksize: int = 100_000) -> dict[str, Any]:
    row_count = 0
    names: list[str] | None = None
    inferred_dtypes: dict[str, set[str]] = {}
    non_missing: dict[str, int] = {}
    missing: dict[str, int] = {}
    minima: dict[str, float] = {}
    maxima: dict[str, float] = {}
    sums: dict[str, float] = {}
    numeric_counts: dict[str, int] = {}
    unique_samples: dict[str, set[str]] = {}

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if names is None:
            names = [str(column) for column in chunk.columns]
            for name in names:
                inferred_dtypes[name] = set()
                non_missing[name] = 0
                missing[name] = 0
                sums[name] = 0.0
                numeric_counts[name] = 0
                unique_samples[name] = set()
        row_count += len(chunk)
        for original_name in chunk.columns:
            name = str(original_name)
            series = chunk[original_name]
            inferred_dtypes[name].add(str(series.dtype))
            valid = series.notna()
            non_missing[name] += int(valid.sum())
            missing[name] += int((~valid).sum())
            if len(unique_samples[name]) < 64:
                values = series[valid].astype(str).drop_duplicates().head(64)
                unique_samples[name].update(values.tolist())
            numeric = pd.to_numeric(series, errors="coerce")
            numeric_valid = numeric.notna()
            count = int(numeric_valid.sum())
            if count:
                values = numeric[numeric_valid].to_numpy(dtype=float)
                local_min = float(np.min(values))
                local_max = float(np.max(values))
                minima[name] = local_min if name not in minima else min(minima[name], local_min)
                maxima[name] = local_max if name not in maxima else max(maxima[name], local_max)
                sums[name] += float(np.sum(values))
                numeric_counts[name] += count

    if names is None:
        raise ValueError(f"empty or unreadable CSV: {path}")

    columns: list[ColumnRecord] = []
    for name in names:
        numeric_count = numeric_counts[name]
        columns.append(
            ColumnRecord(
                name=name,
                inferred_dtype="|".join(sorted(inferred_dtypes[name])),
                non_missing=non_missing[name],
                missing=missing[name],
                minimum=minima.get(name),
                maximum=maxima.get(name),
                mean=(sums[name] / numeric_count) if numeric_count else None,
                unique_sample_count=len(unique_samples[name]),
            )
        )
    return {
        "row_count": row_count,
        "column_count": len(names),
        "columns": [asdict(column) for column in columns],
    }


def discover_session_csvs(root: Path) -> list[Path]:
    preferred = sorted(root.rglob("*_data.csv"))
    if preferred:
        return preferred
    candidates: list[Path] = []
    for path in sorted(root.rglob("*.csv")):
        parent = path.parent
        if any((parent / name).is_file() for name in ("details.txt", "detail.txt")):
            candidates.append(path)
    return candidates


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_inventory_csv(path: Path, records: list[FileRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("path", "size_bytes", "sha256"))
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    data_root = arguments.data.resolve()
    output_root = arguments.output.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"dataset directory does not exist: {data_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    files = [
        FileRecord(
            path=path.relative_to(data_root).as_posix(),
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
        )
        for path in relative_files(data_root)
    ]
    if not files:
        raise RuntimeError("downloaded dataset directory is empty")

    session_paths = discover_session_csvs(data_root)
    if not session_paths:
        raise RuntimeError("no processed session CSVs were discovered")

    sessions: list[dict[str, Any]] = []
    for csv_path in session_paths:
        directory = csv_path.parent
        sessions.append(
            {
                "directory": directory.relative_to(data_root).as_posix(),
                "csv": csv_path.relative_to(data_root).as_posix(),
                "csv_sha256": sha256_file(csv_path),
                "details": read_text_if_present(directory, ("details.txt", "detail.txt")),
                "mouse_id": read_text_if_present(directory, ("mouse_id.txt",)),
                "summary": csv_summary(csv_path),
            }
        )

    total_size = int(sum(record.size_bytes for record in files))
    manifest = {
        "schema_version": 1,
        "dataset_repository": DATASET_REPOSITORY,
        "dataset_commit": DATASET_COMMIT,
        "drive_folder_id": DRIVE_FOLDER_ID,
        "generated_by": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "github_sha": os.environ.get("GITHUB_SHA"),
            "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        },
        "file_count": len(files),
        "total_size_bytes": total_size,
        "session_count": len(sessions),
        "sessions": sessions,
    }
    write_inventory_csv(output_root / "file_inventory.csv", files)
    write_json(output_root / "dataset_manifest.json", manifest)
    print(
        f"inventoried {len(files)} files, {len(sessions)} sessions, "
        f"{total_size / (1024 ** 2):.1f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
