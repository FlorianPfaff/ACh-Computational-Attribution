#!/usr/bin/env python3
"""Run the standalone numerical checks without downloading any source data."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main() -> int:
    commands = [
        [sys.executable, str(script)]
        for script in sorted(ROOT.glob("verify_*.py"))
    ]
    commands += [
        [sys.executable, "real_data/moghadam/verify_evidence.py"],
        [sys.executable, "real_data/moghadam/verify_robustness_evidence.py"],
        [sys.executable, "-m", "pytest", "-q", "real_data/moghadam/tests"],
    ]
    for command in commands:
        print("+", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print("All standalone checks passed. Original simulations have not been rerun.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
