# Reproducing the original simulations

The standalone repository checks its analytic calculations, recorded evidence,
and retrospective empirical code. The original Monte Carlo drivers are a separate
artifact. Checksum verification, replay using frozen outputs, and a fresh simulation
are three different operations.

## Layout and integrity

The archive root must contain two siblings, `paper-identification/` and
`code-identification/`. Keep this layout: the original drivers resolve their
inputs relative to it. Do not copy entire working checkouts into a release.
The allowlist is formed from the four manifest SHA-256 values in
[`evidence/PROVENANCE.json`](../evidence/PROVENANCE.json), the contents of the
manifests, and the original stage locks. It includes the three archival
allocation/composite files, exact predecessor Python/JavaScript inputs from
Bayesian-ACh, and the frozen simulation chunks and reports. Third-party empirical
observations are not part of this simulation bundle.

From this repository root:

```sh
python reproduction/verify_simulation_archive.py /path/to/archive
python reproduction/verify_simulation_archive.py /path/to/original --stage /path/to/new/archive
python verify_exploratory_attribution.py --capsule /path/to/archive/paper-identification/research/learning_information
```

Staging copies bytes exactly, validates the copy, and refuses an existing
destination. Archive integrity can be checked in Windows or Linux.
Use Linux/WSL for the original drivers: some archived path inventories were
recorded using POSIX separators.

## Recompute one study in a fresh directory

Use CPython 3.14.4 on Linux/WSL, Node.js for the original JS cross-check, and
the scientific versions recorded by the simulations:

```sh
python3.14 -m venv .venv-sim
. .venv-sim/bin/activate
python -m pip install -r reproduction/requirements-simulations.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python reproduction/verify_simulation_archive.py /path/to/archive --stage /path/to/new/run --rerun learning_information
```

Replace `learning_information` with the study to rerun. The selected study's
generated outputs, final manifest, and generated reports are omitted; its
original predecessors are retained unchanged. Follow the selected study's
original README in the new run tree. The first study runs from the
`paper-identification/` root. The other three run from their study folders.

| Study | Original run entry point | Verification without refitting |
| --- | --- | --- |
| `purity_power` | `python research/purity_power/run.py freeze`, then its README stages | `python research/purity_power/finalize.py --verify` |
| `purity_frontier` | `python run.py verify-inputs`, then its README stages | `python finalize.py --verify` |
| `identification_followup` | `python run.py verify-inputs`, then its README stages | `python finalize.py --verify` |
| `learning_information` | `python run.py verify-inputs`, then its README stages | `python run.py verify` |

For each later study, the archived predecessor is authoritative; a fresh
predecessor run may make timestamped locks with different hashes. Use the
archived design/calibration and frontier coefficients for exact evaluation
comparisons. The optimizers are wall-clock capped, so refitting can return
different feasible iterates. Record elapsed time separately from the numerical
comparison. Never delete or overwrite the frozen source archive.

## Empirical analyses and publication

The [Moghadam reanalysis](../real_data/moghadam/) uses a separately pinned
public download. Follow its license, checksum and data-fetch instructions;
do not include the raw cache in the simulation release.

Keep the byte-for-byte archive private until the authors review distribution
rights and any local paths embedded in locked audit metadata. Do not redact
originals in place. If needed, create a separately versioned public package
with a new manifest and explicitly document differences from the frozen
originals. Deposit the large archive outside ordinary Git and link its
immutable release and checksum from this repository after approval.
