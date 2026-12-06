# Learning information, conditional ceilings, and matched-cost resets

## 1. Declared experiment and scope of a ceiling

Conditional on the complete observed history H, the inherited experiment is

\[
 Z\mid H\sim N(B(H)\theta,I_r).
\]

Its classes are six nonnegative rays, 15 positive pair cones with coefficient
fractions in [.25,.75], and the origin. A pure target has coefficient vector
e_j. Mixture amplitudes are unrestricted. Coefficients use the original
240-condition normalization, not history-dependent normalization. The neural
noise is independent of H, and the distribution of H is the same for every
candidate neural encoding. A history is one Monte Carlo replication, not an
animal. The learner and sensor are explicitly specified rather than inferred
from biological data.

The procedure family covered here has, **for every realized H and every
admissible null mean**, core false-certification probability at most .05. Its
core uses the reduced observation and any independent auxiliary randomness.
The independent outside-candidate-span residual gate subsequently retains a
call with probability .95. In particular the core may not reuse the residual
gate statistic for its decision. The ceilings do not cover arbitrary rules
that only satisfy an unconditional .05 error guarantee, unknown noise,
unknown filtering, omitted nuisances, or a different gate/core allocation.

Reduction projects away a nuisance span whose coefficients are unrestricted.
A null witness can choose its nuisance coefficient to match the alternative's
nuisance component, so that their remaining Gaussian separation is the
projected distance. Conditional validity at every nuisance coefficient permits
that witness choice separately for each H. Equivalently, the frozen methods
operate directly on the nuisance-invariant reduced experiment above.

## 2. Feasible null witnesses give a Gaussian upper bound

Write b_j for target j and let v belong to any of its 21 competing classes:
the 15 mixture cones, five wrong pure rays, or the origin. Issuing label j
under that null is a false certificate, so its probability is at most alpha.
For two identity-covariance Gaussian distributions separated by d=||b_j-v||,
the Neyman--Pearson lemma bounds target-j core power by

\[
 \Phi(d-z_{1-\alpha}).
\]

This also holds for randomized decisions. The independent gate multiplies
the bound by .95. At exact overlap d=0, the ceiling is .95*.05=.0475,
**not zero**. Particular conservative procedures may abstain always there;
that is different from a universal impossibility of randomized calls.

For each target, select the shortest distance among the admissible witnesses.
Any feasible witness supplies a valid bound: exact projection optimality is
not required. We independently implement two-generator nonnegative least
squares by examining the vertex, both endpoint rays and a stable interior
solution. The mixture generators have coefficient vectors
(.75,.25) and (.25,.75). Saved nonnegative six-code coefficients establish
admissibility; a redundant pair of nonnegative endpoint weights permits
independent reconstruction. A directed inward repair keeps stored fractions
inside their closed allowed interval. Distances are recomputed from those
stored witnesses rather than an unconstrained optimizer objective.

An ill-conditioned interior fit can be skipped in favor of a verified
endpoint or origin witness; this may loosen but cannot invalidate the bound.
An unresolved *observation geometry*, nonfinite result, or unverified witness
receives the trivial gated ceiling .95. A target's own pure ray is an excluded
placeholder, not a null witness. Small distance padding guards against ordinary
floating-point reconstruction error. The implementation and independent
reconstruction are not an interval-arithmetic proof of every upstream SVD.

For d_j(H) so obtained, the desired worst-target bound is

\[
 \min_j P_j(\text{certificate }j)
 \le .95\min_j E_H\Phi(d_j(H)-z_{.95}).
\]

Expectation precedes the minimum over targets. The generally smaller quantity
E_H min_j Phi(...) is **not** an upper bound on minimum average target power.
Within each history, choosing a different competing null for each target is
permitted because validity holds at every null conditional on that history.
Medians of d_j cannot replace this expectation.

This is an application of established Gaussian testing, not a new general
testing theorem. The predecessor capsule cites separating-plane Gaussian
testing in [Goldenshluger, Juditsky and Nemirovski (2015)](https://doi.org/10.1214/15-EJS1054)
and the established selective-inference and data-fission constructions.
The follow-up's contribution is the task-specific ceiling, its independently
verified witnesses, and a controlled reset comparison.

## 3. A uniform finite-energy result for the no-forgetting learner

### A single bank updated on every scored trial

Let the initial Dirichlet concentration be a_0 and let n be the number of
previous updates to that bank. Its gain is g_n=1/(a_0+n+1). Therefore

\[
 \sum_{n=0}^{\infty}g_n^2=\psi_1(a_0+1).
\]

For outcome y and predictive categorical probability vector p_n,
u_n=g_n||e_y-p_n||_2. Since ||e_y-p_n||_2^2<=2,

\[
 \sum_n u_n^2\le2\psi_1(a_0+1).
\]

The first equality is the defining positive-series identity for trigamma;
the update bound is pathwise and needs no outcome-frequency limit.

### The actual three-bank task

Let N_b(t) be the number of revealed updates to bank b before trial t,
A_b(t) indicate that b is the currently scored bank, and D_b(t) indicate its
actual revealed update on trial t. The scored bank updates with conditional
probability 1 during familiarization and .9 during probe trials. Consequently,
conditional on all pre-trial information,

\[
 E[D_b(t)\mid\mathcal F_{t-1}]\ge q A_b(t),\quad q=.9.
\]

An update when b is the alternative bank only strengthens this inequality.
For f(k)=1/(4+k)^2, the count N_b(t) and current-bank indicator are measurable
before the outcome and swap draw. Multiplying and summing gives

\[
 E\sum_{t<T}A_b(t)f(N_b(t))
 \le q^{-1}E\sum_{t<T}D_b(t)f(N_b(t))
 \le q^{-1}\sum_{k=0}^{\infty}f(k).
\]

The last inequality holds because each actual update advances the integer
count once, so no k is charged more than once on the right. Sum over the
three banks, each initialized at (1,1,1), to obtain for **every finite T**

\[
 E\sum_{t<T}g_t^2\le C_g=(3/.9)\psi_1(4)
 =0.9460765191237174,
 \qquad E\sum_{t<T}u_t^2\le C_u=2C_g.
\]

This is an expectation bound, not a uniform per-history energy bound. It
holds for any history-based schedule satisfying the update-probability
condition, including the frozen schedules for each separate budget. The
differently budgeted schedules need **not** be prefixes of one infinite
sequence. A schedule can score a bank repeatedly without updating it on a
particular unlikely history; that does not refute the expectation argument.

For E genuinely fresh independent-context episodes the same proof yields
E*C_g and E*C_u. With retained beliefs there are still only three continuing
counts, so the bounds remain C_g and C_u despite episode markers. This is an
upper-energy comparison; it supplies no lower bound on informative separation.
Letting the number of truly fresh contexts increase with budget removes this
particular uniform constant. It does not establish successful six-code
identification, which still requires separation from mixtures and wrong rays.

## 4. From raw energy to finite Gaussian information

Let E_H insert trial signals into their outcome epochs, F be the known finite
causal sensor convolution, L whiten the known Gaussian noise, and P be the
orthogonal nuisance-removal projector. The recorded budget truncates F; no
extra filter tail is observed. If x_j=(r_j-c_j)/s_j is the frozen standardized
signal, the filtered/whitened outcome-event nuisance removes the offset:

\[
 P L F E_H x_j=s_j^{-1}P L F E_H r_j.
\]

The new episodic experiment includes each episode's outcome-event nuisance,
whose summed span also contains the full offset regressor. Thus the theorem
applies to **raw signals divided by fixed scales**, not to the energy of
unprojected centered signal columns.

Outcome insertion is an isometry. P and the orthonormal reduction are
contractions. The nonnegative sensor kernel has unit sum, giving ||F||<=1
by the discrete convolution inequality, also after finite-budget truncation.
Known stationary AR(1) noise with marginal variance one has

\[
 ||L||^2\le(1+|\rho|)/(1-|\rho|).
\]

For the declared whitening matrix this also follows from the maximum absolute
row sum of its tridiagonal L^T L. Its first row is treated with the stationary
boundary condition, rather than restarting the process at episode boundaries.
The factor is 1 for iid noise and 3 for rho=.5. Accordingly, unit-amplitude
gain and update satisfy

\[
 E\|b_j(H)\|^2\le C_j\|L\|^2/s_j^2=:K_j.
\]

For a fixed coefficient amplitude a, replace K_j by a^2 K_j. This bound assumes
fixed encoding strength and fixed noise, not per-history signal renormalization.
Since H has the same distribution under the origin and target, their joint
(H,Z) Kullback--Leibler divergence is E||b_j(H)||^2/2, at most K_j/2.

The origin is an admissible competing null. To turn expected squared distance
into a power ceiling, define f(x)=Phi(sqrt(x)-z). For x>0,

\[
 f''(x)=-\frac{\phi(\sqrt{x}-z)}{4x^{3/2}}
               (x-z\sqrt{x}+1).
\]

At alpha=.05, z=1.64485362695<2, so the bracket is strictly positive and f
is concave, including its continuous extension at zero. Jensen's inequality
therefore gives the **ungated** origin ceiling

\[
 P_j(\text{core certificate }j)
 \le E f(\|b_j(H)\|^2)\le f(K_j).
\]

Multiply by .95 only when reporting the gated ceiling. The ungated finite
constant is strictly below 1, so increasing the duration of this no-reset
task cannot make these particular unit-strength certificates arbitrarily
reliable within the declared conditionally valid procedure family. This is
distinct from the trivial .95 cap imposed by the residual gate itself.

### Numerical strength is much weaker than the formal conclusion

The frozen scales are s_gain=.12867957830386711 and
s_update=.12003726482520109. Hence iid K_gain=57.13562806789182 and
K_update=131.31794487692548; filtered constants are three times as large.
The iid gated gain ceiling is about .9499999984. The other gated constants
round to .95 in ordinary double-precision CDF evaluation. The saved constants
include the positive ungated shortfall and its log survival probability rather
than reporting a rounded value as mathematical equality to 1.

These bounds establish a uniform finite-information limitation but do **not**
explain practically low certification power by themselves. History-specific
competing-class geometry may yield much sharper numerical ceilings. Nothing
here says all six raw signals decay, that filtering alone caused low power,
or that biological learners obey the specified no-forgetting bank dynamics.

## 5. Sampling uncertainty and the matched-cost test

Each of the 18 archived task configurations is confirmed using 10,000 fresh
whole histories, and each of the 35 fixed episode configurations uses 10,000
whole histories. For each of 53*6=318 target/configuration ceiling means,
the saved history contribution lies in [0,.95]. At family failure .004,
Hoeffding's one-sided simultaneous allowance is

\[
 .95\sqrt{\log(318/.004)/(2\cdot10000)}.
\]

It is added to each target's empirical mean before taking its configuration's
minimum; cap at .95. Sharing histories across configurations does not disturb
the union-bound guarantee. Replays of archived histories are descriptive,
not extra confirmatory independent replications.

The separate .006 failure budget covers all 35*6*2=420 marginal pure-target
binomial proportions. For each target the independent units are whole-history
indices with one independent neural-noise draw, not repeated epochs. Exact
two-sided binomial intervals use tail probability .006/(2*420). Their
simultaneous event protects minima and comparisons to the better of the two
specified controls. The primary lower improvement endpoint subtracts the
larger control upper endpoint from the fresh-arm lower endpoint; the upper
endpoint subtracts the larger control lower endpoint from the fresh-arm
upper endpoint. No independence across these marginal rates is required.
The union of both coverage events has probability at least .99.

Matched-cost comparisons charge introductions and complete cue/outcome/reveal
trials to an identical recording budget. Sensor/noise state is continuous;
fresh contexts reset the learner, not the measurement instrument. Retained-
belief controls share the episode schedules and physical outcome primitives.
Episode-specific nuisance coefficients remain unrestricted. The primary
comparison and all secondary settings are fixed before scientific draws.
An energy increase alone cannot meet the six-code certification target.
No result licenses outcome-driven schedule changes, SNR adjustment, or a new
claim about hippocampal ACh or animal context-reset duration.
