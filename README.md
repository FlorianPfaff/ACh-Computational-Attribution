# ACh Computational Attribution

Reproduction material for investigating whether an acetylcholine response distinguishes prediction-error magnitude, predictive surprise, learning gain, posterior-mean update magnitude, information gain, or local context-change probability.

This repository contains numerical code and evidence, not manuscript source or editorial notes. Its Git history starts independently of the manuscript's history.

## Quick start

Python 3.10–3.12 is the intended environment. The requirements pin the empirical analysis's recorded NumPy, pandas and Matplotlib versions and a compatible set of analysis/testing dependencies. Node.js is optional for vector result figures.

```sh
git clone https://github.com/FlorianPfaff/ACh-Computational-Attribution.git
cd ACh-Computational-Attribution
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell, instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_checks.py
```

The checks validate analytical identities, generated numerical outputs, frozen evidence integrity and empirical unit tests. They do not download raw data or rerun the original Monte Carlo simulations. The `verify_*.py` scripts retain their numerical implementations; checks that inspect unpublished manuscript wording have been removed from this standalone version. Mixed numerical/manuscript checks retain their numerical assertions.

## Reproduction map

| Component | Available material | What can be reproduced |
| --- | --- | --- |
| Six computational scores and crossed confidence/geometry contrasts | `verify_manuscript.py`, `verify_animal_proposal.py`, `verify_unexpectedness.py`, `verify_representation.py` | Scores, exact orderings, counterexamples and count requirements |
| History averaging and acquisition | `verify_history_averaging.py`, `verify_belief_matching.py`, `verify_score_screening.py` | Finite sums, recursions, eligible-event yields and score margins |
| Behavioral and measurement safeguards | `verify_design_refinement.py`, `verify_behavioral_readout.py`, `verify_readability_examples.py` | Analytical examples, readout limitations and conditional contrast calculations |
| Original fixed-grid and learning-task simulations | `evidence/`, `verify_evidence.py` | Verification of original frozen summaries, reports and four result figures; **not full simulation reruns** |
| Exploratory attribution analyses | `verify_exploratory_attribution.py`, `generated/exploratory_attribution_summary.json` | Archived-summary verification; recomputation from the original capsule when it is available |
| Published septal calcium recordings | [`real_data/moghadam/`](real_data/moghadam/README.md) | Locked data download, complete retrospective analysis code, unit tests and compact archived results |

## Regenerate the analytical tables

Use these commands only to regenerate the respective analytical outputs in `generated/`:

```sh
python verify_manuscript.py --write-generated
python verify_history_averaging.py --write-generated
python verify_belief_matching.py --write-generated
python verify_score_screening.py --write-generated
python verify_exploratory_attribution.py --write-generated
```

The last command alone formats the archived exploratory summary rather than recomputing it from original observations. To recompute that analysis from the original learning-information capsule:

```sh
python verify_exploratory_attribution.py --capsule /path/to/learning_information
```

The capsule's input manifest and output chunks must match the archived provenance. The generated LaTeX fragments are numerical table rows only, not the manuscript.

## Figures

```sh
node figures/generate_result_vectors.js
python figures/dirichlet_figure/generate_dirichlet_figure.py --output-dir outputs/dirichlet
```

The first command recreates the four vector result plots (TikZ) from the frozen JSON summaries. The second generates a vector illustration of Dirichlet beliefs. The original four raster result figures are retained unchanged for provenance.

## Original simulation archive — release still required

See the [simulation runbook and SHA-256 verifier](reproduction/README.md) for staging the original archive, recomputing the exploratory attribution summary, and preparing a fresh run without altering frozen predecessors.

The complete original simulation capsules were maintained separately. The frozen numerical summaries, theory, protocol and reproduction instructions in `evidence/` do not contain the full scientific source, predecessor inputs, keyed observations, decision chunks and audit records. In particular, the capsules `purity_power`, `purity_frontier`, `identification_followup` and `learning_information` and their exact dependencies still need an archival release.

See [provenance](evidence/PROVENANCE.json), the [fixed-design results](evidence/fixed_design_results.md), the [learning-study protocol](evidence/learning_information_protocol.md), the [numerical results](evidence/learning_information_results.md) and the [original reproduction instructions](evidence/learning_information_reproduction.md). The analytical checks do not replace these missing capsules. An independent reproduction of the original Monte Carlo simulations is not established by this repository alone.

## Empirical reanalysis

The [reanalysis instructions](real_data/moghadam/README.md) describe the public third-party dataset, checksum-locked download, exact original analysis code, environment and output commands. The source observations are downloaded directly from the original authors rather than redistributed here. The public evidence excludes one execution log containing local filesystem paths; all retained original numerical evidence is unchanged.

## Interpretation

The simulation bounds are conditional on the specified learner, measurement model, reference amplitude and competing encoding family. The subsequent experimental design calculations are not a completed animal experiment. The retrospective neural reanalysis does not identify a unique computational code. Numerical verification and reproducibility must be distinguished from biological validity.

## Release status

A software license and citation metadata should be confirmed by the authors before a formal archival release. The availability of this repository does not alter the rights attached to the third-party source data.
