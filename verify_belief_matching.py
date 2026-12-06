#!/usr/bin/env python3
"""Check a sufficient belief-envelope rule and its paid-acquisition event yield.

Exact finite sums/recursions in floating point; no Monte Carlo, sensor simulation,
animal data, or power analysis. The rule is a subsequent analytical diagnostic,
not a change to any frozen experiment. Requires NumPy and SciPy.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parent
P = np.array([0.2, 0.4, 0.4])
Q = np.array([0.2, 0.7, 0.1])
EPSILON = 0.02
TEST_VISITS = 20
ARMS = (("P-low", P, 17), ("Q-high", Q, 97))


def validate(p: np.ndarray, n: int, epsilon: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if (p.shape != (3,) or not np.isfinite(p).all() or (p <= 0).any()
            or not np.isclose(p.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError("p must be a strictly positive ternary probability vector")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("visit counts must be nonnegative integers")
    if not np.isfinite(epsilon) or not 0 <= epsilon < 0.1:
        raise ValueError("epsilon must lie in [0, .1)")
    return p


def count_law(p: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Include ALL acquisition and test outcomes before the scored visit."""
    p = validate(p, n, EPSILON)
    counts = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)])
    logw = gammaln(n+1) - gammaln(counts+1).sum(axis=1) + counts @ np.log(p)
    logmass = logsumexp(logw)
    if abs(logmass) > 1e-10:
        raise ArithmeticError("multinomial probability mass is not one")
    return counts, np.exp(logw-logmass)


def eligible(counts: np.ndarray, p: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """Use the pre-outcome belief, with an initially uniform Dirichlet prior.

    The 1e-12 tolerance handles only floating-point representations of boundaries.
    Experimental belief uncertainty must be contained inside the envelope too.
    """
    q = (counts + 1) / (counts.sum(axis=-1, keepdims=True) + 3)
    return np.max(np.abs(q-p), axis=-1) <= epsilon + 1e-12


def expected_yield(p: np.ndarray, training: int, visits: int,
                   epsilon: float = EPSILON) -> tuple[float, list[float]]:
    p = validate(p, training, epsilon)
    validate(p, visits, epsilon)
    rates = []
    for k in range(visits):
        counts, w = count_law(p, training+k)
        rates.append(float(w @ eligible(counts, p, epsilon)))
    # The next physical target is independent of its pre-outcome history.
    return float(p[0]*sum(rates)), rates


def probability_at_least_one(p: np.ndarray, training: int, visits: int,
                             epsilon: float = EPSILON) -> float:
    """Exact first-hit recursion, not independent-Bernoulli multiplication.

    mass[i,j] is the probability of counts (i,j,n-i-j) without an eligible
    target yet. A hit is absorbed for bookkeeping only: the experiment has
    a fixed budget and does not stop or stop learning after a hit.
    """
    p = validate(p, training, epsilon)
    validate(p, visits, epsilon)
    mass = np.ones((1, 1))
    hit = 0.0
    for n in range(training + visits):
        i, j = np.indices(mass.shape)
        valid = i+j <= n
        counts = np.stack((i, j, n-i-j), axis=-1)
        ok = valid & (n >= training) & eligible(counts, p, epsilon)
        success = p[0]*mass*ok
        hit += float(success.sum())
        nxt = np.zeros((n+2, n+2))
        nxt[1:, :-1] += p[0]*mass-success
        nxt[:-1, 1:] += p[1]*mass
        nxt[:-1, :-1] += p[2]*mass
        mass = nxt
        if abs(hit+mass.sum()-1.0) > 1e-11:
            raise ArithmeticError("first-hit recursion lost probability mass")
    return hit


def bounds(epsilon: float = EPSILON) -> dict[str, float]:
    """Exact extrema of I on the two simplex boxes, for epsilon in [0,.1)."""
    validate(P, 0, epsilon)
    e = epsilon
    return {
        "I_P_min": float(np.sqrt(1.5)*(.8-e)),
        "I_P_max": float(np.sqrt(.96+2.4*e+2*e*e)),
        "I_Q_min": float(np.sqrt(1.14-3*e+2*e*e)),
        "I_Q_max": float(np.sqrt(1.14+3*e+2*e*e)),
    }


def report() -> dict:
    b = bounds()
    rows = []
    for name, p, training in ARMS:
        expected, rates = expected_yield(p, training, TEST_VISITS)
        rows.append({
            "arm": name, "training_outcomes": training, "test_visits": TEST_VISITS,
            "concentration_before_test": [training+3, training+3+TEST_VISITS-1],
            "expected_all_target_events": round(float(TEST_VISITS*p[0]), 10),
            "eligibility_probabilities_by_test_visit": [round(x, 10) for x in rates],
            "expected_eligible_target_events": round(expected, 10),
            "probability_at_least_one_eligible_target": round(
                probability_at_least_one(p, training, TEST_VISITS), 10),
        })
    return {
        "scope": "Subsequent sufficient-rule audit with stochastic acquisition; no sensor, animal readout, or power.",
        "base_paper_revision": "0a9b73a2feaf84ac64d57e7b4f7d9a97534b480b",
        "prior": [1, 1, 1], "epsilon_per_probability": EPSILON,
        "physical_probabilities": {"P": P.tolist(), "Q": Q.tolist()},
        "rule": "Eligible before the outcome iff the model's entire probability vector lies in its simplex box.",
        "new_outputs_not_frozen_evidence": True,
        "robust_score_bounds": {k: round(v, 10) for k, v in b.items()},
        "minimum_error_gap": round(b["I_Q_min"]-b["I_P_max"], 10),
        "U_P_low_min_all_test_visits": round(b["I_P_min"]/40, 10),
        "U_Q_high_max_all_test_visits": round(b["I_Q_max"]/101, 10),
        "four_context_training_outcomes": 228,
        "four_context_test_outcomes": 80,
        "excluded_costs": "Cue/scene familiarization, introductions, behavior diagnostics, and all timing/recording overhead.",
        "rows": rows,
    }


def outputs() -> dict[Path, str]:
    result = report()
    lines = ["% Generated by verify_belief_matching.py; a new acquisition audit, not frozen evidence.",
             r"\newcommand{\BeliefMatchingRows}{%"]
    for row in result["rows"]:
        lines.append(f'{row["arm"]} & {row["training_outcomes"]} & {row["test_visits"]} & '
                     f'{row["expected_eligible_target_events"]:.3f} & '
                     f'{100*row["probability_at_least_one_eligible_target"]:.2f}' + r"\\")
    return {
        ROOT / "generated/belief_matching_rows.tex": "\n".join(lines+["}"])+"\n",
        ROOT / "generated/belief_matching_summary.json": json.dumps(result, indent=2)+"\n",
    }


def box_vertices(p: np.ndarray, epsilon: float) -> np.ndarray:
    result = []
    for i, j in ((0,1), (0,2), (1,2)):
        for si, sj in itertools.product((-1,1), repeat=2):
            q = p.copy()
            q[i] += si*epsilon
            q[j] += sj*epsilon
            other = 3-i-j
            q[other] = 1-q[i]-q[j]
            if np.max(abs(q-p)) <= epsilon+1e-12:
                result.append(q)
    return np.array(result)


def independent_minimum(p: np.ndarray, epsilon: float) -> float:
    # Projection of e_T onto the box-constrained simplex by a Lagrange multiplier.
    lo, hi = -2.0, 2.0
    e = np.array([1.,0.,0.])
    for _ in range(90):
        mid = (lo+hi)/2
        q = np.clip(e-mid, p-epsilon, p+epsilon)
        if q.sum() > 1:
            lo = mid
        else:
            hi = mid
    return float(np.linalg.norm(e-np.clip(e-(lo+hi)/2, p-epsilon, p+epsilon)))


class BeliefMatchingChecks(unittest.TestCase):
    def test_input_validation(self) -> None:
        for p,n,e in (([.2,.3,.4],2,.02),(P,-1,.02),(P,True,.02),
                      (P,1.5,.02),(P,1,-.01),(P,1,.1),(P,1,float('nan'))):
            with self.assertRaises(ValueError):
                validate(p,n,e)

    def test_bounds_against_independent_optimizers(self) -> None:
        for e in (0.,.01,.02,1/30,.05,.09):
            b = bounds(e)
            for name,p in (("P",P),("Q",Q)):
                vertices = box_vertices(p,e)
                actual_max = np.linalg.norm(np.array([1.,0.,0.])-vertices, axis=1).max()
                assert_allclose(actual_max,b[f"I_{name}_max"],atol=1e-13)
                assert_allclose(independent_minimum(p,e),b[f"I_{name}_min"],atol=1e-13)

    def test_exact_tolerance_threshold_and_reversal(self) -> None:
        for e in (.0,.02,1/30,.04):
            b = bounds(e)
            assert_allclose(b['I_Q_min']**2-b['I_P_max']**2,.18-5.4*e,atol=1e-13)
        b = bounds()
        self.assertGreater(b['I_Q_min'],b['I_P_max'])
        self.assertLess(b['I_Q_max']/101,b['I_P_min']/40)
        self.assertLess(1/101,1/40)

    def test_unknown_increasing_link_and_arbitrary_pooling(self) -> None:
        b=bounds()
        low = np.linspace(b['I_P_min'],b['I_P_max'],51)
        high = np.linspace(b['I_Q_min'],b['I_Q_max'],73)
        wl=np.arange(1,52,dtype=float); wl/=wl.sum()
        wh=np.arange(73,0,-1,dtype=float); wh/=wh.sum()
        for link in (np.log,np.sqrt,lambda x:x*x,lambda x:np.exp(2*x)):
            self.assertGreater(wh@link(high),wl@link(low))
            # Conservative common extrema cover every concentration in each window.
            self.assertLess(link(b['I_Q_max']/101),link(b['I_P_min']/40))

    def test_mass_moments_and_acquisition_not_prescribed(self) -> None:
        for _,p,n0 in ARMS:
            for n in (n0,n0+19):
                counts,w=count_law(p,n)
                assert_allclose(w.sum(),1,atol=1e-13)
                assert_allclose(w@counts,n*p,atol=1e-11)
                mean=(1+n*p)/(3+n)
                assert_allclose(w@((counts+1)/(3+n)),mean,atol=1e-13)
                self.assertGreater(mean[0],p[0])  # uniform prior biases mean toward 1/3

    def test_float_envelope_matches_exact_rational_check(self) -> None:
        for _,p,n0 in ARMS:
            for n in (n0,n0+1,n0+19):
                counts,_=count_law(p,n)
                # Compare integer inequalities using 50*p, exact for these centers.
                center=np.rint(50*p).astype(int)
                exact=np.max(abs(50*(counts+1)-(n+3)*center),axis=1)<=n+3
                np.testing.assert_array_equal(eligible(counts,p),exact)

    def test_first_hit_matches_independent_ordered_enumeration(self) -> None:
        p=P; training=2; visits=3; epsilon=.09
        expected=0.; any_hit=0.
        for sequence in itertools.product(range(3),repeat=training+visits):
            weight=float(np.prod(p[list(sequence)])); c=np.zeros(3,dtype=int); hits=0
            for n,y in enumerate(sequence):
                if n>=training and eligible(c,p,epsilon) and y==0:
                    hits+=1
                c[y]+=1
            expected+=weight*hits
            any_hit+=weight*(hits>0)
        self.assertGreater(expected,0)
        assert_allclose(expected_yield(p,training,visits,epsilon)[0],expected,atol=1e-13)
        assert_allclose(probability_at_least_one(p,training,visits,epsilon),any_hit,atol=1e-13)

    def test_eligibility_is_before_outcome_and_never_changes_sampling(self) -> None:
        c=np.array([3,7,7])  # q=P; assimilating T first would incorrectly exclude it.
        self.assertTrue(eligible(c,P))
        self.assertFalse(eligible(c+np.array([1,0,0]),P))
        self.assertEqual(TEST_VISITS*P[0],4)
        for _,p,n0 in ARMS:
            expected,_=expected_yield(p,n0,TEST_VISITS)
            hit=probability_at_least_one(p,n0,TEST_VISITS)
            self.assertLessEqual(hit,expected)
            self.assertLessEqual(expected,TEST_VISITS*p[0])
            assert_allclose(expected_yield(p,n0,0)[0],0)
            assert_allclose(probability_at_least_one(p,n0,0),0,atol=1e-13)

    def test_generated_outputs_and_tex_links(self) -> None:
        for path,content in outputs().items():
            self.assertEqual(path.read_text(encoding='utf-8'),content)

def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-generated',action='store_true')
    args=parser.parse_args()
    if args.write_generated:
        for path,content in outputs().items():
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content,encoding='utf-8')
    result=unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(BeliefMatchingChecks))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':
    raise SystemExit(main())
