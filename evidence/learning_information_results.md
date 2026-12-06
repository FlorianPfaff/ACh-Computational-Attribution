# Learning-information limits and matched-cost fresh contexts

## 1. Prespecified result

The original policy-1, 960-trial filtered task has a fresh-confirmation
**simultaneous worst-target certification-power ceiling of 9.258%**.
Its minimum target-averaged bound estimate is 7.002%;
the reported ceiling includes the prespecified one-sided Monte Carlo allowance.

For the primary matched-cost comparison (2,880 paid epochs, four fresh
episodes, filtered measurements, three-epoch introductions), selective
inference has estimated minimum power **0.000%**
with simultaneous interval **[0.000%, 0.118%]**.
Its estimated improvement over the stronger of the single-episode and four-retained-episode
controls is **0.000 percentage points**, with simultaneous
interval **[-0.118, 0.118] points**.

The primary fresh-context experiment itself has a simultaneous worst-target
power ceiling of **11.656%**, compared with
**9.262%** for one continuous
episode and **9.049%** for four
retained-belief episodes. These are limits for the entire covered conditional
decision family, not merely performance estimates for the implemented rules.
Thus, at the declared encoding strength and measurement assumptions,
the primary fresh-context design cannot attain the prespecified 80%
worst-target power benchmark by changing only its inference algorithm.

| Prespecified research target | Outcome |
|---|---|
| Original primary information ceiling below 20% | Met |
| Primary gain at least 10 points with simultaneous improvement above zero | Not met |
| Primary minimum-power simultaneous lower bound at least 80% | Not met |

All fixed comparisons are retained below. Secondary settings do not replace
the primary comparison. A failed constructive target is a completed negative
result, not a reason to tune the task, encoding amplitude, or analysis.

## 2. Established analytic results

For a single Dirichlet bank with initial concentration a0, gain has total
squared energy trigamma(a0+1), and squared update magnitude is at most twice
that value. For the declared three-bank no-forgetting task, the scored
bank updates with conditional probability at least .9. Therefore, uniformly
over every finite budget, expected raw squared gain is bounded by
**0.946076519124**, and update energy by
**1.892153038247**. Retained-belief
episode markers do not replenish these bounds. E genuinely fresh episodes
permit E times the corresponding bound, but that alone does not guarantee
separation from the competing code classes.

The outcome-event nuisance removes the fixed normalization offset. Unit-area
filtering and nuisance projection are contractions; known AR(.5) whitening
has squared operator norm at most three. Applying a Gaussian origin-null
test and Jensen's inequality gives the following uniform constants:

| Measurement | Code | Observed squared-energy upper bound | Gated origin ceiling | Ungated shortfall from one |
|---|---|---:|---:|---:|
| iid | gain | 57.135628 | 94.999999841% | 1.66992e-09 |
| iid | update_l2 | 131.317945 | 95.000000000% | 4.87357e-23 |
| filtered | gain | 171.406884 | 95.000000000% | 1.21164e-30 |
| filtered | update_l2 | 393.953835 | 95.000000000% | 2.42435e-74 |

**These general constants are practically loose.** They establish finite
information under the declared no-reset model, not a practically small power
ceiling by themselves. Their nonzero ungated shortfalls distinguish this
result from the trivial 95% cap imposed by the independent residual gate.
The numerical task-specific ceilings below use closer competing witnesses.
Differently budgeted schedules are not treated as prefixes of one infinite
sequence. These results do not assert that every candidate signal decays.

## 3. Fresh confirmation of the archived experiment

Each of the 18 original configurations was evaluated using 10,000 newly
generated whole histories from the frozen confirmation stream. Archived
decisions and geometry were replayed separately and do not constitute extra
confirmatory replications. The ceiling averages each target over histories
before taking the minimum over the six targets.

| Original primary target | Mean conditional bound | Simultaneous upper bound |
|---|---:|---:|
| Innovation | 10.122% | 12.379% |
| Surprise | 9.895% | 12.151% |
| Gain | 7.002% | 9.258% |
| Update magnitude | 7.113% | 9.369% |
| Information gain | 8.710% | 10.966% |
| Change probability | 10.654% | 12.910% |

![Fresh confirmation ceilings](outputs/figure_task_ceilings.png)

| Policy | Trials | Measurement | Minimum mean bound | Simultaneous power ceiling |
|---:|---:|---|---:|---:|
| 1 | 240 | iid | 9.002% | 11.259% |
| 1 | 240 | filtered | 6.732% | 8.988% |
| 1 | 960 | iid | 9.643% | 11.899% |
| 1 | 960 | filtered | 7.002% | 9.258% |
| 1 | 3840 | iid | 10.032% | 12.289% |
| 1 | 3840 | filtered | 7.163% | 9.420% |
| 5 | 240 | iid | 9.039% | 11.295% |
| 5 | 240 | filtered | 6.748% | 9.005% |
| 5 | 960 | iid | 9.676% | 11.933% |
| 5 | 960 | filtered | 7.016% | 9.272% |
| 5 | 3840 | iid | 10.068% | 12.324% |
| 5 | 3840 | filtered | 7.178% | 9.435% |
| 8 | 240 | iid | 8.913% | 11.170% |
| 8 | 240 | filtered | 6.696% | 8.953% |
| 8 | 960 | iid | 9.631% | 11.888% |
| 8 | 960 | filtered | 6.998% | 9.254% |
| 8 | 3840 | iid | 10.033% | 12.290% |
| 8 | 3840 | filtered | 7.165% | 9.421% |

These ceilings apply to **every procedure in the covered history-conditional
core-.05 / independent-.95-gate family**, not just the two implemented rules.
They do not limit every procedure with only an unconditional error guarantee.
Null witnesses may depend on the history because validity is required for
every history and every admissible null mean. Exact overlap permits a .0475
gated ceiling, not a universal zero-power conclusion. Unresolved empirical
geometry, including fewer than six retained directions, instead receives
the conservative .95 fallback specified before evaluation.

### Which competitor limits the original primary bound?

The frozen simultaneous summary's limiting target is **Gain**.
Across its resolved sampled histories, the closest saved admissible witnesses
were: **Gain + Update magnitude mixture: 10,000**. These are counts in the 10,000 sampled histories,
not a statement about every possible learning history.

The median distance to its chosen competing witness was **0.1958698**
reduced noise units, compared with **2.3409774** to the origin.
The close competing computation therefore supplies a much sharper
witness than the no-signal origin in these sampled histories. The
certification ceiling concerns excluding an admissible competing
code, not a claim that the target signal is literally absent or
indistinguishable from zero. Nor do these median distances constitute
a power bound or establish reliable signal detection by themselves.

All six targets are reported below. Distances use the saved feasible
witnesses, including conservative numerical padding. Quantiles summarize
resolved histories only, with fallback counts shown explicitly; they have
**no additional simultaneous confidence guarantee** and do not change any
method, bound, primary comparison, or acceptance criterion.

| Target | Closest witness counts in sampled histories | Chosen distance: 5% / median / 95% | Origin distance: 5% / median / 95% | Fallbacks |
|---|---|---|---|---:|
| Innovation | Innovation + Surprise mixture: 33; Innovation + Information gain mixture: 9,967 | 0.37826 / 0.39536 / 0.43620 | 8.03121 / 8.97953 / 9.93691 | 0 |
| Surprise | Innovation + Surprise mixture: 22; Surprise + Information gain mixture: 9,978 | 0.37263 / 0.38432 / 0.40869 | 8.47285 / 9.45609 / 10.53035 | 0 |
| Gain | Gain + Update magnitude mixture: 10,000 | 0.14480 / 0.19587 / 0.24427 | 2.33571 / 2.34098 / 2.34248 | 0 |
| Update magnitude | Gain + Update magnitude mixture: 8,689; Update magnitude + Information gain mixture: 1,311 | 0.14893 / 0.20343 / 0.25823 | 2.01554 / 2.14026 / 2.23997 | 0 |
| Information gain | Update magnitude + Information gain mixture: 10,000 | 0.24929 / 0.31367 / 0.37734 | 1.27274 / 1.37005 / 1.54195 | 0 |
| Change probability | Information gain + Change probability mixture: 10,000 | 0.40464 / 0.42814 / 0.45848 | 8.01342 / 9.25562 / 10.65477 | 0 |

The full 22-class tallies and these quantiles are preserved in
`outputs/witness_diagnostics.json` and sealed with their input checkpoints.

## 4. Matched-cost fresh-context experiment

Fresh and retained arms share physical outcomes and noise innovations, but
only genuinely fresh contexts restart Dirichlet counts. All introductions,
familiarization, cues, outcomes, and reveals consume the same total epoch
budget. The filter and stationary AR noise run continuously across episode
boundaries; there is no free tail or sensor reset. Original normalization
and one common neural encoding coefficient vector are fixed across episodes.

| Primary-budget arm | Selective minimum power | Simultaneous interval | Conditional-model ceiling |
|---|---:|---|---:|
| One continuous episode | 0.000% | [0.000%, 0.118%] | 9.262% |
| Four fresh episodes (primary) | 0.000% | [0.000%, 0.118%] | 11.656% |
| Four retained-belief episodes | 0.000% | [0.000%, 0.118%] | 9.049% |

![Primary matched-cost comparison](outputs/figure_matched_cost.png)

### Primary six-target selective powers

| Target | Correct certificates / 10,000 | Power | Simultaneous interval |
|---|---:|---:|---|
| Innovation | 108 | 1.080% | [0.688%, 1.600%] |
| Surprise | 2 | 0.020% | [0.000%, 0.169%] |
| Gain | 404 | 4.040% | [3.240%, 4.960%] |
| Update magnitude | 0 | 0.000% | [0.000%, 0.118%] |
| Information gain | 26 | 0.260% | [0.095%, 0.556%] |
| Change probability | 384 | 3.840% | [3.060%, 4.739%] |
### False-certificate diagnostics for the primary comparison

The following are gated false-label counts, reported separately from
correct certification power. Each origin case has one observation per
whole history. The pooled mixture total combines 135 prespecified cells
on the same first 1,000 histories: those generator/history observations
are correlated through their shared histories and are **not** 135,000
independent Bernoulli trials. The largest single-cell count is the
descriptive maximum across that fixed mixture panel, not a new selected
hypothesis test.

| Primary-budget arm | Method | Origin false / observations | Pooled mixture false / observations | Largest single-mixture false / observations |
|---|---|---:|---:|---:|
| One continuous episode | Frozen fission | 5 / 10,000 | 211 / 135,000 | 16 / 1,000 |
| One continuous episode | Full-data selective | 4 / 10,000 | 278 / 135,000 | 26 / 1,000 |
| Four fresh episodes (primary) | Frozen fission | 3 / 10,000 | 214 / 135,000 | 24 / 1,000 |
| Four fresh episodes (primary) | Full-data selective | 7 / 10,000 | 305 / 135,000 | 34 / 1,000 |
| Four retained-belief episodes | Frozen fission | 5 / 10,000 | 140 / 135,000 | 14 / 1,000 |
| Four retained-belief episodes | Full-data selective | 5 / 10,000 | 187 / 135,000 | 20 / 1,000 |

These counts have **no additional simultaneous inferential guarantee**.
Small or zero diagnostic counts do not prove zero error or replace the
analytic continuous-family guarantee over unbounded null amplitudes.
All individual null-cell counts, including every secondary configuration,
remain in `outputs/summary.json`; no null case is omitted from the archive.


### Energy is not synonymous with code discrimination

The following means describe total energy at each separately specified budget.
Raw energy is the sum of squared unstandardized scores; projected energy is
the squared signal norm after fixed standardization, continuous sensor
filtering, whitening, and full episode-specific nuisance removal. Its
history average equals twice the origin-versus-unit-target Gaussian KL
divergence in the reduced experiment, not six-way separating information. These are
different units. Their figure is descriptive, without an additional
simultaneous uncertainty claim or a claim of causal mediation.

![Budget-specific raw and projected signal energy](outputs/figure_information_energy.png)

| Primary-budget arm | Raw gain energy | Projected gain energy | Raw update energy | Projected update energy |
|---|---:|---:|---:|---:|
| 1 continuous | 0.842243 | 5.452989 | 0.504368 | 4.540853 |
| 4 fresh | 3.263962 | 7.796757 | 1.980068 | 8.034988 |
| 4 retained | 0.842820 | 1.953370 | 0.509917 | 2.035950 |
| 8 fresh | 6.267511 | 9.512722 | 3.846519 | 10.534461 |
| 8 retained | 0.843881 | 1.189964 | 0.514215 | 1.370309 |

In the direct four-episode fresh-versus-retained comparison, the mean raw
gain energy is **3.263962 versus 0.842820**;
the mean projected gain energy is
**7.796757 versus 1.953370**.
For update magnitude the corresponding raw energies are
**1.980068 versus 0.509917**,
and projected energies are
**8.034988 versus 2.035950**.
The observed gain-energy means therefore show replenishment by fresh
contexts within this model; these descriptive mean comparisons have
no separate simultaneous uncertainty claim.
Yet the simultaneous primary six-code ceiling remains **11.656%**.
Replenishing signal energy has therefore not made the primary design
capable of high-power six-code certification: the ceiling establishes
that limitation independently of the two evaluated methods' low power.

### All 35 prespecified comparisons

Each power cell gives the estimated minimum gated correct power and its simultaneous
interval. The last column is a certified upper bound for the conditional
decision family, not an achieved power or a promise of a tight bracket.

| Epochs | Measurement | Episodes / treatment / introduction | Fission power [interval] | Selective power [interval] | Ceiling |
|---:|---|---|---|---|---:|
| 720 | iid | 1 / retained / 3 epochs | 0.010% [0.000%, 0.146%] | 0.000% [0.000%, 0.118%] | 11.250% |
| 720 | iid | 4 / fresh / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 13.038% |
| 720 | iid | 4 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 10.442% |
| 720 | iid | 8 / fresh / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 11.739% |
| 720 | iid | 8 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.789% |
| 720 | filtered | 1 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 8.984% |
| 720 | filtered | 4 / fresh / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.722% |
| 720 | filtered | 4 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 8.636% |
| 720 | filtered | 8 / fresh / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.210% |
| 720 | filtered | 8 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 8.352% |
| 2880 | iid | 1 / retained / 3 epochs | 0.010% [0.000%, 0.146%] | 0.010% [0.000%, 0.146%] | 11.908% |
| 2880 | iid | 4 / fresh / 3 epochs | 0.050% [0.003%, 0.229%] | 0.190% [0.056%, 0.455%] | 18.078% |
| 2880 | iid | 4 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.010% [0.000%, 0.146%] | 11.402% |
| 2880 | iid | 8 / fresh / 3 epochs | 0.200% [0.061%, 0.470%] | 0.550% [0.286%, 0.944%] | 23.170% |
| 2880 | iid | 8 / retained / 3 epochs | 0.010% [0.000%, 0.146%] | 0.020% [0.000%, 0.169%] | 11.026% |
| 2880 | filtered | 1 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.262% |
| 2880 | filtered | 4 / fresh / 3 epochs | 0.010% [0.000%, 0.146%] | 0.000% [0.000%, 0.118%] | 11.656% |
| 2880 | filtered | 4 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.049% |
| 2880 | filtered | 8 / fresh / 3 epochs | 0.000% [0.000%, 0.118%] | 0.020% [0.000%, 0.169%] | 13.482% |
| 2880 | filtered | 8 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 8.887% |
| 11520 | iid | 1 / retained / 3 epochs | 0.010% [0.000%, 0.146%] | 0.010% [0.000%, 0.146%] | 12.286% |
| 11520 | iid | 4 / fresh / 3 epochs | 0.290% [0.113%, 0.598%] | 0.300% [0.119%, 0.612%] | 19.943% |
| 11520 | iid | 4 / retained / 3 epochs | 0.020% [0.000%, 0.169%] | 0.000% [0.000%, 0.118%] | 11.945% |
| 11520 | iid | 8 / fresh / 3 epochs | 1.070% [0.680%, 1.587%] | 2.250% [1.662%, 2.962%] | 27.515% |
| 11520 | iid | 8 / retained / 3 epochs | 0.010% [0.000%, 0.146%] | 0.010% [0.000%, 0.146%] | 11.733% |
| 11520 | filtered | 1 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.419% |
| 11520 | filtered | 4 / fresh / 3 epochs | 0.010% [0.000%, 0.146%] | 0.010% [0.000%, 0.146%] | 12.344% |
| 11520 | filtered | 4 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.277% |
| 11520 | filtered | 8 / fresh / 3 epochs | 0.010% [0.000%, 0.146%] | 0.030% [0.000%, 0.190%] | 15.019% |
| 11520 | filtered | 8 / retained / 3 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.189% |
| 2880 | filtered | 1 / retained / 30 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.265% |
| 2880 | filtered | 4 / fresh / 30 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 11.626% |
| 2880 | filtered | 4 / retained / 30 epochs | 0.000% [0.000%, 0.118%] | 0.000% [0.000%, 0.118%] | 9.045% |
| 2880 | filtered | 8 / fresh / 30 epochs | 0.000% [0.000%, 0.118%] | 0.010% [0.000%, 0.146%] | 13.378% |
| 2880 | filtered | 8 / retained / 30 epochs | 0.010% [0.000%, 0.146%] | 0.000% [0.000%, 0.118%] | 8.870% |

There were 0 forced-abstention histories across the 350,000 episode
history/configuration instances, and 0 target-level conservative
bound fallbacks across the 530,000 fresh history/configuration instances.
All remain in their denominators. Counts, label histograms, gate outcomes,
selection accuracy and selected-and-core-correct counts are preserved in
`outputs/summary.json`; per-observation blockers and labels are in the NPZ
checkpoints. No failed comparison has been dropped.

## 5. Uncertainty, limitations, and stopping

The familywise failure budget is .01: .004 for 318 one-sided bounded-mean
ceilings and .006 for 420 exact binomial power intervals. Together they give
**at least 99% joint coverage** for the specified powers and ceilings under
the declared model. Shared histories, targets and methods do not invalidate
the Bonferroni construction. Independent replication is across whole-history
indices, not across epochs or repeated uses of a history. Conservative
endpoint subtraction accounts for both controls in the primary improvement.

There are 180,000 fresh original-task history/configuration instances and
350,000 fresh episode instances. Evaluation uses 7,175,000 generator/history
neural observations: six pure codes and the origin on all 10,000 histories
per episode configuration, plus 135 fixed mixture cases on the first 1,000.
Mixture and origin false-certificate counts are diagnostics. The proof, not
a finite simulation grid, supplies continuous-family error control.

The result requires fixed linear encoding, known covariance and filtering,
the specified nuisance span, the declared learner and positive two-code
mixtures with 25–75% coefficient fractions. It excludes arbitrary weak
contamination, signed/higher-order mixtures, unknown monotone links,
estimated covariance, forgetting and alternative learning models. A unit
effect in reference-grid units is not an empirically calibrated ACh SNR.
The first five signals condition on the current bank; the sixth is a local
cued-swap posterior, not a full switching/run-length observer.

Neither a hypothetical fresh-context reset nor its three- or thirty-epoch
introduction cost is validated animal behavior. No biological code is
identified. Low power does not prove structural non-identifiability; a
loose ceiling does not prove an effective procedure exists. This study
makes no near-optimality claim. Established results, numerical evidence and
these unresolved modeling questions must remain distinct.

The fixed study stops here regardless of its target outcomes. There is no
post-result schedule search, SNR adjustment, renormalization, nuisance
relaxation, or addition of forgetting. A different remedy requires a new
prospectively specified study.

## 6. Independent checks and provenance

Archived replay, aggregate count/witness/interval reconstruction and the
independent dense-geometry audit all passed. These are independently
authored computational audits, not external peer review. Completion tests
are recorded in `outputs/tests.json`. Scientific source/input freezes
precede new outcomes; reporting code is explicitly non-decision code.

- `purity_power`: 43 predecessor manifest files unchanged; manifest SHA-256 `d57a12ccef9f4d8375ddb2111da9aa1d93e681e9cbaafcf568155a652cad3f16`.
- `purity_frontier`: 93 predecessor manifest files unchanged; manifest SHA-256 `ff9e29387022a7ef1a63735b116825ea2edf489caa4b603a76f35d2d1bed7394`.
- `identification_followup`: 5,546 predecessor manifest files unchanged; manifest SHA-256 `e662622b3957a51864af022c95f8d6f285acc75f825e049b19e07f80f60439ab`.

The code repository, predecessor capsules and manuscript are preserved.
No commit or push is part of this study. Reproduction and non-overwriting
verification commands are in `README.md`; numerical conventions and audit
interpretation are in `NUMERICAL_REPORT.md`. `MANIFEST.json`, generated
only after these reports, inventories every capsule source and output.
