#!/usr/bin/env python3
"""Check static belief/readout ambiguity in the proposed behavioral pilot.

Deterministic identities for an illustrative softmax observer, not animal
results or a parameter-recovery/power study. Dynamic learning constraints may
break the static ambiguity. Selection-coverage examples check a separate risk
of screening estimated states; they are not calibration of the animal task.
Requires NumPy and SciPy; no frozen evidence is read.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from statistics import NormalDist
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
PAIRS = tuple(combinations(range(3), 2))


def predictions(p: np.ndarray) -> np.ndarray:
    """Validate a strictly positive ternary predictive distribution."""
    p = np.asarray(p, dtype=float)
    if (p.shape != (3,) or not np.isfinite(p).all() or (p <= 0).any()
            or not np.isclose(p.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError('p must be a positive ternary probability vector')
    return p


def report_probabilities(p: np.ndarray, beta: float, *,
                         bias: float = 0., lapse: float = 0.) -> np.ndarray:
    """Probability of selecting the first icon in each offered pair.

    Correct forecasts receive the same unit reward; the third outcome is still
    sampled. Bias and lapse describe a fixed report side, not extra evidence.
    """
    p = predictions(p)
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be finite and positive')
    if not np.isfinite(bias) or not np.isfinite(lapse) or not 0 <= lapse <= 1:
        raise ValueError('bias must be finite and lapse must lie in [0, 1]')
    logits = np.array([beta * (p[i] - p[j]) + bias for i, j in PAIRS])
    return lapse / 2 + (1 - lapse) * expit(logits)


def rescale(p: np.ndarray, beta: float, c: float) -> tuple[np.ndarray, float]:
    """Contract beliefs towards uniform and compensate with choice sensitivity."""
    p = predictions(p)
    if not np.isfinite(c) or not 0 < c <= 1:
        raise ValueError('c must lie in (0, 1]')
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be finite and positive')
    return np.full(3, 1 / 3) + c * (p - 1 / 3), beta / c


class BehavioralReadoutChecks(unittest.TestCase):
    def test_every_pair_and_bias_lapse_are_invariant(self) -> None:
        for p in ([.2, .4, .4], [.2, .7, .1], [.7, .2, .1], [.1, .2, .7]):
            for c in (.25, .5, .8):
                for beta in (.5, 2., 6.):
                    p2, beta2 = rescale(p, beta, c)
                    for bias, lapse in ((0., 0.), (.3, .08), (-.2, .15)):
                        assert_allclose(
                            report_probabilities(p2, beta2, bias=bias, lapse=lapse),
                            report_probabilities(p, beta, bias=bias, lapse=lapse),
                            atol=1e-14, rtol=1e-14)

    def test_same_choices_do_not_identify_target_surprise(self) -> None:
        p = np.array([.2, .4, .4])
        p2, beta2 = rescale(p, 2., .5)
        assert_allclose(p2, [4 / 15, 11 / 30, 11 / 30])
        assert_allclose(beta2, 4.)
        self.assertNotAlmostEqual(-np.log(p[0]), -np.log(p2[0]))
        first = report_probabilities(p, 2.)
        second = report_probabilities(p2, beta2)
        # Identical likelihoods for repeated held-out choices of either icon.
        for answers in ((0, 0, 0), (0, 1, 1), (1, 1, 1)):
            a = np.array(answers)
            ll = lambda r: np.sum(a * np.log(r) + (1 - a) * np.log1p(-r))
            assert_allclose(ll(first), ll(second), atol=1e-14)

    def test_shared_rescaling_preserves_target_equalities(self) -> None:
        # Do not overclaim: this common scaling need not destroy cross-cue ties.
        p2, b1 = rescale([.2, .4, .4], 2., .5)
        q2, b2 = rescale([.2, .7, .1], 2., .5)
        assert_allclose(p2[0], q2[0])
        assert_allclose(b1, b2)

    def test_independently_fixed_reference_can_break_the_ambiguity(self) -> None:
        anchor = np.array([.7, .2, .1])
        # If the reference belief is independently fixed, it cannot be rescaled.
        self.assertGreater(np.max(np.abs(report_probabilities(anchor, 2.)
                                        - report_probabilities(anchor, 4.))), .05)

    def test_static_equivalence_is_not_dynamic_impossibility(self) -> None:
        p = np.array([.2, .4, .4])
        p2, beta2 = rescale(p, 2., .5)
        # Same known concentration and one actual count update: no free refit.
        e = np.array([1., 0., 0.])
        next1 = (20 * p + e) / 21
        next2 = (20 * p2 + e) / 21
        self.assertGreater(np.max(np.abs(report_probabilities(next1, 2.)
                                        - report_probabilities(next2, beta2))), .01)
        # Changing readout sensitivity can also change reports without learning.
        self.assertGreater(np.max(np.abs(report_probabilities(p, 2.)
                                        - report_probabilities(p, 4.))), .05)

    def test_validation_and_manuscript_scope(self) -> None:
        for p, b in (([.2, .3, .4], 2), ([0., .5, .5], 2),
                     ([.2, .4, .4], 0), ([.2, .4, .4], np.nan)):
            with self.assertRaises(ValueError):
                report_probabilities(p, b)
        for c in (0, -1, 2, np.nan):
            with self.assertRaises(ValueError):
                rescale([.2, .4, .4], 2, c)

class SelectionCoverageChecks(unittest.TestCase):
    """Elementary examples, not empirical coverage estimates for our readout."""

    def test_marginal_normal_intervals_can_all_miss_after_screening(self) -> None:
        # X~N(theta,1), C=[X-z,X+z] has exact 95% marginal coverage for all theta.
        # At theta=0, accept only when C is contained in the positive half-line.
        normal = NormalDist()
        delta = .05
        z = normal.inv_cdf(1 - delta / 2)
        coverage = normal.cdf(z) - normal.cdf(-z)
        acceptance = 1 - normal.cdf(z)
        assert_allclose(coverage, 1 - delta, atol=1e-14)
        assert_allclose(acceptance, delta / 2, atol=1e-14)
        for x in z + np.array([1e-6, .1, 1., 5.]):
            interval = (x - z, x + z)
            self.assertGreater(interval[0], 0.)  # Eligibility implies miscoverage.
        # P(miss AND accept)=P(X>z), so selected coverage is zero, not 95%.
        conditional_miscoverage = acceptance / acceptance
        self.assertEqual(conditional_miscoverage, 1.)

    def test_conditional_bound_without_independence(self) -> None:
        # Exhaust all joint mass tables with denominator 20 for (M,E).
        # This includes dependence between the interval error and screening.
        for neither in range(21):
            for miss_only in range(21 - neither):
                for eligible_only in range(21 - neither - miss_only):
                    both = 20 - neither - miss_only - eligible_only
                    pm = (miss_only + both) / 20
                    pe = (eligible_only + both) / 20
                    if pe == 0:
                        continue
                    conditional = both / (eligible_only + both)
                    self.assertLessEqual(conditional, min(1., pm / pe) + 1e-14)
        # A 5% marginal miss rate can become 50% on a 10%-eligible subset.
        assert_allclose(.05 / .10, .50)

    def test_pointwise_coverage_is_not_simultaneous(self) -> None:
        # Exactly one of twenty sets misses, each with equal probability.
        # Each has 95% coverage, yet no complete history is wholly covered.
        misses = np.eye(20, dtype=bool)
        weights = np.full(20, 1 / 20)
        assert_allclose(weights @ misses, np.full(20, .05))
        assert_allclose(weights @ misses.any(axis=1), 1.)
        # Paying for a whole-window error event needs its own guarantee.
        adjusted = np.vstack((np.zeros((1, 20), dtype=bool), misses))
        adjusted_weights = np.r_[.95, np.full(20, .05 / 20)]
        assert_allclose(adjusted_weights @ adjusted.any(axis=1), .05)

if __name__ == '__main__':
    unittest.main(verbosity=2)
