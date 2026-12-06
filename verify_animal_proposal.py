#!/usr/bin/env python3
"""Check formulas used in the proposed animal-task section, not animal feasibility.

Requires NumPy and SciPy plus verify_manuscript.py from this repository.
No sampling, power result, or reproduction of the frozen capsules is performed.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from verify_manuscript import P, Q, scores


ROOT = Path(__file__).resolve().parent


def contrast_sign(values: np.ndarray) -> np.ndarray:
    """Use a tolerance to distinguish exact theoretical ties from roundoff."""
    return np.where(np.abs(values) < 1e-12, 0, np.sign(values)).astype(int)


class AnimalProposalChecks(unittest.TestCase):
    def test_four_context_response_signs(self) -> None:
        # Column order is I, S, G, U, K, R. Same h and r_T throughout.
        expected_alternatives = np.array([1, 0, 0, 1, 0, 0])
        expected_confidence = np.array([0, 0, 1, 1, 1, 0])
        for concentration in (20, 100):
            np.testing.assert_array_equal(
                contrast_sign(scores(Q, concentration) - scores(P, concentration)),
                expected_alternatives,
            )
        for prediction in (P, Q):
            np.testing.assert_array_equal(
                contrast_sign(scores(prediction, 20) - scores(prediction, 100)),
                expected_confidence,
            )

    def test_entropy_specificity_control(self) -> None:
        entropy = lambda p: -float(np.dot(p, np.log(p)))
        self.assertLess(entropy(Q), entropy(P))
        # Entropy depends only on p, not the evidence concentration.
        for p in (P, Q):
            assert_allclose(entropy(20 * p / np.sum(20 * p)),
                            entropy(100 * p / np.sum(100 * p)))

    def test_pairwise_report_does_not_change_outcome_law(self) -> None:
        # A unit reward for correctly choosing one offered category has expected
        # reward p_i, not p_i/(p_i+p_j); the third category is still possible.
        for p in (P, Q):
            for i, j in ((0, 1), (0, 2), (1, 2)):
                payout_i = np.eye(3)[i]
                assert_allclose(np.dot(p, payout_i), p[i])
                self.assertGreater(1 - p[i] - p[j], 0)
        # Querying only the most probable category would miss this distinction.
        self.assertLess(P[0], P[2])
        self.assertGreater(Q[0], Q[2])

    def test_followup_modules_have_the_stated_scope(self) -> None:
        # Vary p_T at fixed A: gain stays fixed, realized KL does not.
        other = np.array([.1, .45, .45])
        assert_allclose(scores(P, 20)[2], scores(other, 20)[2])
        self.assertNotAlmostEqual(scores(P, 20)[4], scores(other, 20)[4])
        # Vary r_T: all five current-context conditional scores remain fixed,
        # but the local posterior AND full-switching predictive surprise vary.
        a = scores(P, 20, hazard=.1, alternative=.1)
        b = scores(P, 20, hazard=.1, alternative=.7)
        assert_allclose(a[:5], b[:5])
        self.assertGreater(b[5], a[5])
        full_surprise_a = -np.log(.9 * P[0] + .1 * .1)
        full_surprise_b = -np.log(.9 * P[0] + .1 * .7)
        self.assertNotAlmostEqual(full_surprise_a, full_surprise_b)

if __name__ == "__main__":
    unittest.main(verbosity=2)
