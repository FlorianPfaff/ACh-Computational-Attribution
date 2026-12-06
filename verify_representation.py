#!/usr/bin/env python3
"""Check the representation counterexample; not a neural or power simulation.

Outcome-feature vectors are columns of a fixed matrix. Requires NumPy only.
The frozen categorical scores and numerical results are not changed.
"""
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

ROOT = Path(__file__).resolve().parent
P = np.array([.2, .4, .4])
Q = np.array([.2, .7, .1])
FEATURES = np.array([[0., 1., 0.], [0., 0., 3.]])


def feature_error(p: np.ndarray, features: np.ndarray) -> float:
    """Outcome 1 error in a fixed feature space, with no fitted response link."""
    return float(np.linalg.norm(features[:, 0] - features @ p))


class RepresentationChecks(unittest.TestCase):
    def test_identity_representation_recovers_categorical_scores(self) -> None:
        for p, squared in ((P, .96), (Q, 1.14)):
            value = feature_error(p, np.eye(3))
            assert_allclose(value ** 2, squared, atol=1e-14)
            assert_allclose(value, np.linalg.norm(np.array([1., 0., 0.]) - p))

    def test_nondegenerate_features_reverse_error_but_not_surprise(self) -> None:
        # The three feature vectors are affinely independent, not collapsed labels.
        differences = FEATURES[:, 1:] - FEATURES[:, [0]]
        self.assertEqual(np.linalg.matrix_rank(differences), 2)
        ip, iq = feature_error(P, FEATURES), feature_error(Q, FEATURES)
        assert_allclose([ip ** 2, iq ** 2], [1.60, .58], atol=1e-14)
        self.assertGreater(ip, iq)
        self.assertLess(feature_error(P, np.eye(3)), feature_error(Q, np.eye(3)))
        assert_allclose(-np.log(P[0]), -np.log(Q[0]))
        # Unknown increasing output curves do not undo a strict ordering.
        for link in (lambda x: x, np.log, np.sqrt, lambda x: x ** 2):
            self.assertGreater(link(ip), link(iq))
        # The diagonal comparison no longer has opposite error/update signs.
        self.assertLess(iq / 101, ip / 21)

    def test_feature_mean_update_uses_the_same_representation(self) -> None:
        for features in (np.eye(3), FEATURES):
            for p in (P, Q):
                for concentration in (5, 20, 50, 100):
                    posterior = (concentration * p + np.array([1., 0., 0.]))
                    posterior /= concentration + 1
                    movement = np.linalg.norm(features @ posterior - features @ p)
                    assert_allclose(movement, feature_error(p, features) / (concentration + 1),
                                    atol=1e-14)

    def test_shared_translation_rotation_and_scale(self) -> None:
        # Distances, not an arbitrary origin or axis convention, cause the reversal.
        rotation = np.array([[0., -1.], [1., 0.]])
        translated = FEATURES + np.array([[2.], [4.]])
        for p in (P, Q):
            expected = feature_error(p, FEATURES)
            assert_allclose(feature_error(p, translated), expected, atol=1e-14)
            assert_allclose(feature_error(p, rotation @ FEATURES), expected, atol=1e-14)
            assert_allclose(feature_error(p, 7 * FEATURES), 7 * expected, atol=1e-14)
        # L1 categorical mismatch gives a tie instead, as the text still states.
        for p in (P, Q):
            assert_allclose(np.linalg.norm(np.array([1., 0., 0.]) - p, ord=1), 1.6)

if __name__ == '__main__':
    unittest.main(verbosity=2)
