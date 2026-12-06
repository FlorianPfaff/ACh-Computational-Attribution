"""Verify copied evidence and figures; does not rerun the original analyses."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "evidence" / "PROVENANCE.json").read_text())
for record in manifest["copies"]:
    path = root / record["destination"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != record["sha256"]:
        raise SystemExit(f"SHA-256 mismatch: {path}")
print(f"Verified {len(manifest['copies'])} frozen evidence/figure copies.")
print("Full simulation reproduction requires the separately maintained capsules.")
