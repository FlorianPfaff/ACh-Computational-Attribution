#!/usr/bin/env python3
"""Download and safely extract the public Moghadam et al. processed archive."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import stat
import time
import zipfile
from pathlib import Path

import gdown

ARCHIVE_FILE_ID = "15BK-5h9BNOI2zEvC-BbjtPiec7vh9Qat"
ARCHIVE_NAME = "all_data.zip"
ARCHIVE_SIZE_BYTES = 611_497_723
ARCHIVE_SHA256 = "eb36477b863dcd0fe94812fd1ce44277c10602c8c92a95fb08a22ec580246f95"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """Extract a ZIP while rejecting path traversal and symbolic links."""

    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if target != destination and destination not in target.parents:
                raise RuntimeError(f"archive path escapes destination: {member.filename}")
            file_type = (member.external_attr >> 16) & 0o170000
            if file_type == stat.S_IFLNK:
                raise RuntimeError(f"archive contains symbolic link: {member.filename}")
        handle.extractall(destination)


def verify_archive(archive: Path) -> None:
    observed_size = archive.stat().st_size
    if observed_size != ARCHIVE_SIZE_BYTES:
        raise RuntimeError(
            f"archive size drift: expected {ARCHIVE_SIZE_BYTES}, observed {observed_size}"
        )
    observed_sha256 = sha256(archive)
    if observed_sha256 != ARCHIVE_SHA256:
        raise RuntimeError(
            f"archive checksum drift: expected {ARCHIVE_SHA256}, observed {observed_sha256}"
        )


def download_archive(output: Path, attempts: int, retry_delay: float) -> Path:
    """Download the locked archive directly, retrying transient Drive failures."""

    archive = output / ARCHIVE_NAME
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        try:
            result = gdown.download(
                id=ARCHIVE_FILE_ID,
                output=str(archive),
                quiet=False,
                use_cookies=False,
                resume=True,
            )
            if not result or not archive.is_file():
                raise RuntimeError("Google Drive returned no archive")
            verify_archive(archive)
            return archive
        except Exception as error:  # noqa: BLE001 - preserve third-party failure detail
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
            if attempt == attempts:
                break
            sleep_seconds = retry_delay * attempt
            print(f"download attempt {attempt} failed; retrying in {sleep_seconds:.0f}s")
            time.sleep(sleep_seconds)
    raise RuntimeError("locked archive download failed after retries:\n" + "\n".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--retry-delay", type=float, default=15.0)
    arguments = parser.parse_args()
    if arguments.attempts < 1:
        raise ValueError("attempts must be positive")
    if arguments.retry_delay < 0.0:
        raise ValueError("retry-delay must be non-negative")

    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = download_archive(output, arguments.attempts, arguments.retry_delay)

    extracted = output / "extracted"
    if extracted.exists():
        shutil.rmtree(extracted)
    print(f"extracting {archive.name} into {extracted}")
    safe_extract_zip(archive, extracted)

    extracted_files = sum(1 for path in extracted.rglob("*") if path.is_file())
    if extracted_files == 0:
        raise RuntimeError("archive extraction produced no files")
    print(
        f"verified {archive.name} and extracted {extracted_files} files into {extracted}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
