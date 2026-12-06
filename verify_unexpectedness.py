#!/usr/bin/env python3
"""Check the mismatch/Bayesian-surprise counterexample, not biological validity.

Uses the manuscript score helper and an independent general Dirichlet KL
expression. Run alongside verify_manuscript.py and verify_evidence.py.
No frozen evidence or generated table is changed.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from verify_manuscript import P, Q, general_dirichlet_kl, scores, signature

ROOT = Path(__file__).resolve().parent


class UnexpectednessChecks(unittest.TestCase):
    def test_same_predictions_different_belief_revision(self) -> None:
        low, high = scores(P, 20), scores(P, 100)
        assert_allclose(low[:2], high[:2], rtol=0, atol=0)
        assert_allclose(low[0], np.sqrt(.96), atol=1e-14)
        for concentration, values in ((20, low), (100, high)):
            prior = concentration * P
            posterior = prior + np.array([1., 0., 0.])
            assert_allclose(values[4], general_dirichlet_kl(posterior, prior),
                            atol=2e-12, rtol=1e-10)
        self.assertGreater(low[3], high[3])
        self.assertGreater(low[4], high[4])
        # The discrepancy is not a rounding artifact or a changed prediction.
        self.assertGreater(low[4] - high[4], .07)

    def test_same_information_gain_different_mismatch(self) -> None:
        for concentration in (20, 100):
            first, second = scores(P, concentration), scores(Q, concentration)
            assert_allclose(first[4], second[4], rtol=0, atol=0)
            self.assertGreater(second[0], first[0])

    def test_binary_fixed_confidence_equivalence_is_preserved(self) -> None:
        probabilities = np.array([.03, .1, .2, .5, .8, .95])
        values = np.array([scores(np.array([p, 1 - p]), 20)
                           for p in probabilities])
        assert_allclose(values[:, 0], np.sqrt(2) * (1 - probabilities))
        assert_allclose(values[:, 1], -np.log(1 - values[:, 0] / np.sqrt(2)))
        orders = [signature(values[:, j]) for j in (0, 1, 3, 4, 5)]
        self.assertEqual(len(set(orders)), 1)
        self.assertEqual(set(signature(values[:, 2])), {0})

if __name__ == "__main__":
    unittest.main(verbosity=2)
