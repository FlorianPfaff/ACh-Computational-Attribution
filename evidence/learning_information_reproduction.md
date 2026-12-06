# Numerical implementation and evidence interpretation

This document describes numerical conventions, not a new decision rule. The
complete generated results and all fixed comparison tables are in `RESULTS.md`.
Scientific sources and the protocol are frozen before fresh histories. Reporting
and independent audit implementations may be added after that freeze but cannot
alter the decisions, witness menu, hypothesis family, or acceptance criteria.

## Exact completion and reproduction supplement

The original `README.md` is part of the scientific source freeze and remains
unchanged. Its abbreviated sequence omits the independently added geometry
audit and creation of the documentary completion-test record required by the
report. The complete command sequence below supplies those non-decision steps.
Run it from this capsule directory in a **separate output-free reproduction
copy**, with the unchanged predecessor capsules and code repository in the same
relative locations. Do not remove completed outputs or manifests to rerun them.
Python must have NumPy, SciPy, mpmath, Matplotlib and pytest installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python run.py verify-inputs
python run.py freeze-protocol
python completion_checks.py
python run.py replay
python run.py theory-checks
python run.py generate --workers 16
python run.py evaluate --workers 16
python run.py certify
python run.py audit
python audit_geometry.py
python run.py report
python run.py finalize
python run.py verify
```

`completion_checks.py` runs only the four fixed test modules (`test_bounds.py`,
`test_episodes.py`, `test_pipeline.py`, `test_audit.py`) and exclusively creates
`outputs/tests.json` plus its hash seal. It does not run scientific evaluation.
The completed capsule's original test record was created from that same fixed
suite; the runner preserves and verifies it rather than replacing it. A failed
test run is recorded and sealed before stopping. An unsealed partial record
also stops for inspection. `audit_geometry.py` checks already saved examples
and writes `outputs/audit_geometry.json` with its own seal; it does not change
the scientific decisions. No manual undocumented JSON creation is needed.

To inspect an already completed capsule without rerunning tests, audits, or
science, use:

```sh
python completion_checks.py --verify
python run.py verify
```

Reproduction creates new provenance timestamps and may have harmless
floating-point/version differences; it is not a promise that independently
created manifest hashes equal the original capsule's hash. Verification of the
distributed completed capsule, in contrast, requires exact recorded hashes.

## Computation and preservation

The capsule reuses the immutable inference implementations through its local
adapter. It changes no package API, manuscript, predecessor capsule, or Git
history. Known-covariance inference occurs in at most six reduced coordinates;
full-epoch history generation, filtering, nuisance construction, and physical
noise projection preserve the paid observation budget. CPU parallelism and
single-threaded BLAS do not affect keyed random streams.

There are 53 fixed configurations: 18 new confirmations of archived designs
and 35 new episode comparisons. Each has 10,000 independent whole-history
indices. Matching deliberately shares primitive histories and noise across
arms/settings, so these are 530,000 history/configuration instances, not
530,000 mutually independent histories across every configuration. Marginal
independence across history indices is the requirement for the reported
intervals. Seven principal generators and 135 diagnostic mixture generators
yield 7,175,000 neural observations in the episode experiment.

Every scientific checkpoint is created exclusively and sealed with hashes.
Already sealed checkpoints can be verified and resumed. An incomplete unsealed
checkpoint stops the pipeline for inspection; it is not silently overwritten
or replaced with a new draw. Reporting similarly refuses to overwrite its
artifacts. The final manifest inventories every source/output file other than
caches and itself; read-only verification checks both file hashes and inventory.

## Geometry, gates, and witnesses

Nuisance projection is over the full paid epoch record. The episode block-QR
optimization is checked against an independently computed global nuisance
span. Known finite sensor support permits this optimization; it does not reset
the filter or AR noise at episode boundaries. Episode-specific baseline/drift,
inherited event terms, and introduction-onset terms all remain in the declared
nuisance family.

The residual gate and reduced observation are orthogonal projections of the
same full-epoch Gaussian noise. The gate is never independently redrawn to
improve a result. Independent full-epoch fission noise supplies its additional
randomization. Geometry and neural observations are reconstructed from seed
keys in the independent audits.

All witnesses are saved in the six original code coefficients. Mixture
witnesses are nonnegative combinations of the two 25–75% endpoint rays.
Their coefficients establish admissibility even if a projection is suboptimal.
Distances are recomputed from saved feasible witnesses; conservative roundoff
padding avoids claiming an unchecked optimizer objective as a valid distance.
Near-collinear interior fitting may be skipped in favor of a safe face witness.
Empirical unresolved/rank-truncated geometry receives a .95 ceiling, not zero.
A purely mathematical exactly overlapping Gaussian target has a .0475 gated
ceiling; a particular implemented rule may instead always abstain there.

Conservative floating-point tolerances and independent reconstruction are not
fully validated interval arithmetic for every SVD or special-function call.
Numerically unresolved inference abstains and remains in its denominator.
The inherited selective procedure's fixed high-precision fallback is unchanged.

## Statistical accounting

The Monte Carlo allowance for the 318 bound means is
`.95*sqrt(log(318/.004)/(2*10000))`. Each per-history contribution is already
gated, so it is not multiplied by .95 again. Bounds are averaged separately
for each target before minimizing across targets. Averaging history-specific
minima would incorrectly overstate the strength of the worst-target ceiling.

The 420 marginal pure-target powers use exact two-sided binomial intervals
with tail probability `.006/(2*420)`. Configuration-level minimum-power
intervals take minima of target endpoints. Comparison with the stronger of
two controls takes the maximum control endpoint before subtraction. These
simultaneous constructions do not require independence between methods,
targets, controls, or settings. Combining the .004 and .006 failure budgets
gives at least 99% coverage under the declared model.

Origin and mixture false-certificate counts, selection accuracy, conditional
validation performance, and energy summaries are diagnostics. They have no
additional simultaneous inferential guarantee unless explicitly stated. The
continuous-family guarantee comes from the analytic proof, not a finite set
of null simulations. In particular, the 135 diagnostic mixtures do not replace
the unbounded-amplitude null family.

## Reading the energy result and figures

The finite-energy theorem concerns gain and update in a fixed-bank,
no-forgetting learner. It is a uniform expected-energy result, not a pathwise
bound for every possible history. Fixed normalization offsets disappear under
the included event nuisance; raw standardized energy, not the unprojected
centered design's norm, enters the proof. General origin-based constants are
very loose under the fixed reference scales. Log survival probabilities retain
their mathematical positive shortfalls when ordinary CDFs round to one.

The energy figure compares total energies at separately specified budgets,
not cumulative prefixes of one fixed infinite schedule. Raw-score energy and
the whitened, filtered, nuisance-projected squared signal norm have different
units. Their plotted means are descriptive. Added raw energy need not increase
the shortest distance to competing mixtures, and neither necessarily produces
useful six-code certification.

The ceiling figure uses fresh confirmation histories; crosses show empirical
means of bound contributions, not achieved certification power. The matched-
cost figure separates achieved-power intervals from decision-family upper
ceilings. A gap between them is not evidence of optimality or a justified
invitation to tune after observing outcomes.

The primary-witness table is a non-decision description of already audited
saved geometries. It retains all six targets and all 22 class tallies in
`outputs/witness_diagnostics.json`, with 5th/50th/95th-percentile distances to
the chosen feasible witness and the origin. Its limiting-target label comes
from the frozen primary summary. Tallies refer to sampled histories, not every
possible history. Quantiles are descriptive and do not supply an additional
confidence guarantee. A close competing mixture is an identification obstacle,
not evidence that the target signal is absent or indistinguishable from zero.

## Independent reconstruction and final scope

`outputs/archive_replay.json` records the archived decision/geometry replay;
`outputs/audit.json` records independent reconstruction of fresh witnesses,
counts, intervals, gates, and comparisons; `outputs/audit_geometry.json`
records the additional independently authored geometry checks. These are
computational audits, not external peer review. `outputs/tests.json` records
the completion test run, and `outputs/environment.json` records the runtime.
The manifest verifies complete sources and outputs and checks every predecessor
against its existing manifest.

### Preserved audit-only repair

The first full-audit attempt stopped before completing its first configuration:
NumPy 2 attempted to coerce the recording budget 720 into the saved `int8`
rank dtype in `budget - rank - nuisance_rank`. This was independent-verification
arithmetic, not a scientific worker, bound, inference, or summary failure.
The unsealed non-decision auditor now promotes all three operands to `int64`.
Three regression tests cover the 720, 2,880, and 11,520 epoch budgets; the
supplemental audit-only suite passed all 13 tests.

The failure, before/after auditor source hashes, and supplemental test result
are preserved in `outputs/audit_failure_attempt_1.json`,
`outputs/audit_source_revision_1.json`, and `outputs/tests_audit_repair_1.json`,
sealed together by `outputs/audit_repair_1.lock.json`. The original sealed
52-test completion record remains unchanged. No scientific source, random
stream, generated observation, method decision, witness, or certified result
was changed. The full audit is rerun on the same completed evidence; its
successful final result is recorded separately rather than replacing this
failed-attempt record.

All targets, assumptions, negative outcomes, and secondary comparisons remain
fixed. Fresh-context resets and introduction durations are model assumptions,
not demonstrations about animal learning. Known sensor/noise and fixed linear
encoding are not substitutes for physiological calibration. The study makes
no ACh mechanism claim, no universal non-identifiability claim, and no assertion
that the tested procedure is near-optimal. A failed remedy stops this study;
it does not authorize outcome-driven changes to SNR, schedules, nuisance terms,
normalization, or forgetting.
