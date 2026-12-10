"""Verify the frozen simulation bundle; optionally stage an exact local copy."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]
PAPER = "paper-identification"

def checked(root, relative):
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe manifest path: {relative}")
    path = root.joinpath(*name.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes root: {relative}")
    return path

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()

def verified_records(source):
    public = read(REPO / "evidence" / "PROVENANCE.json")
    records = {}
    def add(name, sha, size=None):
        if name in records:
            old_sha, old_size = records[name]
            if old_sha != sha or (size is not None and old_size is not None and size != old_size):
                raise ValueError(f"Conflicting locks for {name}")
            if size is None:
                size = old_size
        records[name] = sha, size
    for lock in public["source_manifest_hashes"]:
        name = lock["source"]
        manifest = checked(source, name)
        if digest(manifest) != lock["sha256"]:
            raise ValueError(f"Original manifest hash mismatch: {name}")
        add(name, lock["sha256"])
        directory = PurePosixPath(name).parent
        data = read(manifest)
        for row in data["files"]:
            add((directory / row["path"]).as_posix(), row["sha256"], row["bytes"])
        # The four drivers resolve stage-lock entries relative to source.
        for row in data["files"]:
            file_name = PurePosixPath(row["path"])
            if file_name.parent != PurePosixPath("outputs") or not file_name.name.endswith("lock.json"):
                continue
            path = checked(source, (directory / file_name).as_posix())
            if digest(path) != row["sha256"]:
                raise ValueError(f"Stage lock changed: {path.name}")
            for item in read(path).get("files", []):
                ref = item["path"]
                if not ref.startswith((PAPER + "/", "code-identification/")):
                    raise ValueError(f"Unexpected stage-lock path: {ref}")
                add(ref, item["sha256"], item.get("bytes"))
        print(f'{lock["capsule"]}: manifest matches; {len(data["files"]):,} listed files', flush=True)
    return records

def verify(source, records):
    bad = []
    total = 0
    for name, (sha, size) in sorted(records.items()):
        path = checked(source, name)
        if not path.is_file():
            bad.append((name, "missing"))
            continue
        actual = path.stat().st_size
        if size is not None and size != actual:
            bad.append((name, "wrong size"))
        elif digest(path) != sha:
            bad.append((name, "wrong SHA-256"))
        total += actual
    if bad:
        for name, issue in bad[:30]:
            print(f"{issue}: {name}", file=sys.stderr)
        raise ValueError(f"{len(bad)} invalid or missing files")
    print(f"Verified {len(records):,} files ({total:,} bytes).", flush=True)

CAPSULES = ("purity_power", "purity_frontier", "identification_followup", "learning_information")

def for_rerun(records, capsule):
    """Keep immutable predecessors but remove generated files of the selected study."""
    selected = CAPSULES.index(capsule)
    result = {}
    for name, value in records.items():
        parts = PurePosixPath(name).parts
        if parts[:2] == (PAPER, "research") and len(parts) >= 4 and parts[2] in CAPSULES:
            index = CAPSULES.index(parts[2])
            if index > selected:
                continue
            if index == selected and (
                parts[3] in {"outputs", "MANIFEST.json", "NUMERICAL_REPORT.md"}
                or (parts[3] == "RESULTS.md" and selected >= 2)
            ):
                continue
        result[name] = value
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing paper-identification and code-identification")
    parser.add_argument("--stage", type=Path, help="copy only verified files to a new directory, then verify the copy")
    parser.add_argument("--rerun", choices=CAPSULES, help="stage source for one fresh run; keep original predecessors")
    args = parser.parse_args()
    if args.rerun and args.stage is None:
        parser.error("--rerun requires --stage")
    source = args.root.resolve()
    target = args.stage.resolve() if args.stage else None
    if target and (target.exists() or target.is_relative_to(source) or source.is_relative_to(target)):
        parser.error("--stage must be a new directory outside the source tree")
    records = verified_records(source)
    if args.rerun:
        records = for_rerun(records, args.rerun)
    verify(source, records)
    if target:
        target.mkdir(parents=True, exist_ok=False)
        for name in sorted(records):
            dest = checked(target, name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(checked(source, name), dest)
        # Preserve the upstream license if present; excluded from scientific locks.
        license_file = source / "code-identification" / "LICENSE"
        if license_file.is_file():
            shutil.copyfile(license_file, target / "code-identification" / "LICENSE")
        verify(target, records)
        print(f"Staged archive: {target}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Archive verification failed: {exc}")
