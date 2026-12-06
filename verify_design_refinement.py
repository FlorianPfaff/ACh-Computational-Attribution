#!/usr/bin/env python3
"""Check the analytical refinement of the proposed animal task.

These deterministic checks do not simulate animal data, estimate power, or
reproduce the frozen scientific capsules. Requires NumPy and SciPy.
"""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import digamma, gammaln

ROOT = Path(__file__).resolve().parent
P = np.array([0.2, 0.4, 0.4])
Q = np.array([0.2, 0.7, 0.1])


def candidate_values(p: np.ndarray, concentration: int) -> np.ndarray:
    """Return I, S, G, U, K, R and predictive entropy for target index zero.

    Use actual posterior-mean movement and the general Dirichlet KL formula,
    independently of the simplified identities used in the manuscript.
    """
    prior = concentration * p
    post = prior + np.array([1.0, 0.0, 0.0])
    information = (gammaln(post.sum()) - gammaln(post).sum()
                   - gammaln(prior.sum()) + gammaln(prior).sum()
                   + ((post - prior) * (digamma(post) - digamma(post.sum()))).sum())
    hazard, alternate = 0.1, 1 / 3
    return np.array([
        np.linalg.norm(np.array([1.0, 0.0, 0.0]) - p),
        -np.log(p[0]),
        1 / (concentration + 1),
        np.linalg.norm(post / post.sum() - p),
        information,
        hazard * alternate / ((1 - hazard) * p[0] + hazard * alternate),
        -np.dot(p, np.log(p)),
    ])


def signs(values: np.ndarray) -> np.ndarray:
    return np.where(np.abs(values) < 1e-11, 0, np.sign(values)).astype(int)


class DesignRefinementChecks(unittest.TestCase):
    def test_diagonal_reverses_error_and_learning_scores(self) -> None:
        low, high = candidate_values(P, 20), candidate_values(Q, 100)
        assert_array_equal(signs(high - low), [1, 0, -1, -1, -1, 0, -1])
        innovation_ratio = np.sqrt(1.14 / 0.96)
        gain_ratio = 101 / 21
        self.assertGreater(gain_ratio, innovation_ratio)
        assert_allclose(high[3] / low[3], innovation_ratio / gain_ratio)
        assert_allclose(high[4], -np.log(.2) + digamma(21) - digamma(101), atol=1e-12)
        assert_allclose(low[4], -np.log(.2) + digamma(5) - digamma(21), atol=1e-12)

    def test_shared_increasing_links_preserve_direction(self) -> None:
        low, high = candidate_values(P, 20), candidate_values(Q, 100)
        expected = signs(high - low)
        for link in (lambda x: x, np.log, np.sqrt, lambda x: x ** 2,
                     lambda x: 2 + np.arcsinh(x)):
            assert_array_equal(signs(link(high) - link(low)), expected)
        # Unknown decreasing encoding reverses the prediction: orientation matters.
        assert_array_equal(signs(-high + low), -expected)

    def test_gain_window_and_target_accounting(self) -> None:
        initial_gap = 1 / 21 - 1 / 101
        previous = initial_gap
        for k in (0, 1, 20, 100, 500):
            actual = 1 / (21 + k) - 1 / (101 + k)
            assert_allclose(actual, 80 / ((21 + k) * (101 + k)))
            self.assertLessEqual(actual, previous)
            previous = actual
        remaining = (1 / 121 - 1 / 201) / initial_gap
        assert_allclose(remaining, 0.08720858517330701)
        self.assertEqual(f'{100 * remaining:.2f}', '8.72')
        assert_allclose(100 * P[0], 20)  # expected events, not guaranteed events
        geometry_fraction = np.sqrt(1.14 / .96) - 1
        self.assertEqual(f'{100 * geometry_fraction:.2f}', '8.97')

    def test_mean_order_does_not_imply_nonlinear_mean_order(self) -> None:
        # A deterministic counterexample; no sampling or empirical claim.
        first = np.array([1.0, 9.0])
        second = np.array([6.0, 6.0])
        self.assertLess(first.mean(), second.mean())
        self.assertGreater(np.square(first).mean(), np.square(second).mean())
        # For pointwise-ordered matched histories, increasing links preserve order.
        smaller = np.array([1.0, 3.0])
        larger = np.array([2.0, 4.0])
        self.assertTrue(np.all(smaller < larger))
        self.assertLess(np.log(smaller).mean(), np.log(larger).mean())

    def test_cue_specific_target_offsets_can_absorb_the_pattern(self) -> None:
        values = np.array([candidate_values(p, a) for a in (20, 100) for p in (P, Q)])
        nuisance = np.eye(4)  # one unconstrained target offset for each cue
        for column in values.T:
            fit, *_ = np.linalg.lstsq(nuisance, column, rcond=None)
            assert_allclose(nuisance @ fit, column, atol=1e-12)

class MeasurementReadoutChecks(unittest.TestCase):
    """Fixed-readout algebra; neither photometry data nor a calibrated estimator."""

    def test_positive_unit_area_kernel_can_reverse_onset_contrast(self) -> None:
        # Two adjacent events, H then L; the full filter tails are retained.
        kernel = np.array([.6, .4])
        f = np.array([[kernel[0], 0.], [kernel[1], kernel[0]],
                      [0., kernel[1]]])
        amplitudes = np.array([1.1, 1.0])
        onset_difference = np.array([1., -1., 0.])
        assert_allclose(f.sum(axis=0), [1., 1.])
        self.assertTrue(np.all(f >= 0.))
        self.assertGreater(amplitudes[0] - amplitudes[1], 0.)
        assert_allclose(onset_difference @ f, [.2, -.6])
        assert_allclose(onset_difference @ (f @ amplitudes), -.38)
        # This is unequal event mixing, not a negative physical sensor kernel.

    def test_isolation_and_nuisance_cancellation_restore_expected_contrast(self) -> None:
        f = np.array([[.6, 0.], [.4, .6], [0., .4]])
        nuisance = np.ones((3, 1))
        design = np.column_stack((f, nuisance))
        desired = np.array([1., -1., 0.])
        readout = np.linalg.solve(design.T, desired)
        assert_allclose(f.T @ readout, [1., -1.], atol=1e-13)
        assert_allclose(readout @ nuisance, [0.], atol=1e-13)
        # Independent least-squares amplitude extraction gives the same contrast.
        amplitudes = np.array([1.1, 1.0])
        for baseline in (-100., 0., 100.):
            mean = f @ amplitudes + nuisance[:, 0] * baseline
            fit, *_ = np.linalg.lstsq(design, mean, rcond=None)
            assert_allclose(readout @ mean, fit[0] - fit[1], atol=1e-12)
            assert_allclose(readout @ mean, .1, atol=1e-12)
        # Exact cancellation is not a guarantee of useful variance.
        naive = np.array([1., -1., 0.])
        self.assertGreater(readout @ readout, naive @ naive)

    def test_convex_event_weights_preserve_range_separated_orders(self) -> None:
        high_error = np.array([1.04, 1.07, 1.09])
        low_error = np.array([.96, .98, 1.00])
        high_update = np.array([.009, .010, .0108])
        low_update = np.array([.024, .036, .045])
        high_weights = np.array([.15, .60, .25])
        low_weights = np.array([.70, .20, .10])
        weights = np.r_[high_weights, -low_weights, 0., 0.]
        assert_allclose([high_weights.sum(), low_weights.sum()], [1., 1.])
        for link in (lambda x: x, np.log, np.sqrt, lambda x: x**2):
            for offset in (-100., 0., 100.):
                for high, low, sign in ((high_error, low_error, 1),
                                        (high_update, low_update, -1)):
                    amplitudes = np.r_[link(high)+offset, link(low)+offset,
                                       -1e6, 1e6]
                    contrast = weights @ amplitudes
                    self.assertGreater(sign * contrast, 0.)
                    minimum_gap = (link(high).min()-link(low).max() if sign == 1
                                   else link(low).min()-link(high).max())
                    self.assertGreaterEqual(sign * contrast, minimum_gap-1e-12)

    def test_leakage_or_unbalanced_or_negative_weights_break_guarantee(self) -> None:
        # An unrelated event can dominate even with correct target weights.
        self.assertLess(np.array([1., -1., -.01]) @ np.array([1.1, 1., 100.]), 0.)
        # Unbalanced totals fail to remove a shared encoded offset.
        w = np.array([1., -.5])
        a = np.array([1.1, 1.])
        self.assertGreater(w @ a, 0.)
        self.assertLess(w @ (a - 10.), 0.)
        # Balanced totals alone do not suffice when a within-arm weight is negative.
        self.assertLess(np.array([-1., 2., -1.]) @ np.array([3., 1., .5]), 0.)
        # If X contains the target contrast itself, isolation and orthogonality conflict.
        desired = np.array([1., -1.])
        assert_allclose(desired @ desired, 2.)  # cannot also equal zero

class PopulationContrastChecks(unittest.TestCase):
    """Aggregation identities, not animal data or a population inference method."""

    def test_separate_trial_pooling_can_reverse_every_paired_effect(self) -> None:
        low = np.array([0., 10.])
        high = low + 1.
        high_counts = np.array([9, 1])
        low_counts = np.array([1, 9])
        assert_allclose(high - low, [1., 1.])
        pooled = (np.average(high, weights=high_counts)
                  - np.average(low, weights=low_counts))
        assert_allclose(pooled, -7.)
        # Independent construction of the full noiseless trial arrays.
        assert_allclose(np.repeat(high, high_counts).mean()
                        - np.repeat(low, low_counts).mean(), pooled)
        assert_allclose((high - low).mean(), 1.)

    def test_common_animal_weights_preserve_each_unanimous_direction(self) -> None:
        # Links may vary between animals, but not between arms within an animal.
        links = (lambda x: x, lambda x: 10. + np.log(x),
                 lambda x: -3. + 2.*np.sqrt(x), lambda x: 7. + x*x)
        low = candidate_values(P, 20)
        high = candidate_values(Q, 100)
        for column, sign in ((0, 1), (3, -1)):
            ml = np.array([link(low[column]) for link in links])
            mh = np.array([link(high[column]) for link in links])
            differences = mh - ml
            self.assertTrue(np.all(sign*differences > 0.))
            for weights in (np.full(4, .25), np.array([.7, .1, .15, .05]),
                            np.array([0., 0., 1., 0.])):
                assert_allclose(weights.sum(), 1.)
                aggregate = weights @ differences
                assert_allclose(aggregate, weights @ mh - weights @ ml,
                                atol=1e-13)
                self.assertGreater(sign*aggregate, 0.)
                self.assertGreaterEqual(sign*aggregate,
                                        np.min(sign*differences)-1e-13)

    def test_population_sign_and_incomplete_pairs_do_not_identify_individuals(self) -> None:
        mixed_directions = np.array([2., 2., -1.])
        self.assertGreater(mixed_directions.mean(), 0.)
        self.assertTrue(np.any(mixed_directions < 0.))
        # Same observed paired subset, two possible values for an unobserved pair.
        observed = np.array([1., 1.])
        positive_completion = np.r_[observed, 4.]
        negative_completion = np.r_[observed, -4.]
        self.assertGreater(positive_completion.mean(), 0.)
        self.assertLess(negative_completion.mean(), 0.)
        zero_filled = np.r_[observed, 0.].mean()
        self.assertNotAlmostEqual(zero_filled, positive_completion.mean())
        self.assertNotAlmostEqual(zero_filled, negative_completion.mean())

def minimum_variance_readout(design: np.ndarray, covariance: np.ndarray,
                             target: np.ndarray) -> tuple[np.ndarray, float]:
    """Solve the conditional linear diagnostic with an explicit feasibility check.

    This small analytical-test helper assumes known inputs, not fitted animal
    quantities. Cholesky whitening and SVD avoid forming the normal equations
    for the actual solve. Rank and residual tolerances are numerical choices,
    not certified statistical coverage or robustness to sensor uncertainty.
    """
    d = np.asarray(design, dtype=float)
    s = np.asarray(covariance, dtype=float)
    t = np.asarray(target, dtype=float)
    if (d.ndim != 2 or min(d.shape) == 0 or s.shape != (d.shape[0], d.shape[0])
            or t.shape != (d.shape[1],) or not np.isfinite(d).all()
            or not np.isfinite(s).all() or not np.isfinite(t).all()
            or not np.allclose(s, s.T, atol=1e-13, rtol=1e-13)):
        raise ValueError('finite conformable design, target and symmetric covariance required')
    try:
        chol = np.linalg.cholesky(s)
    except np.linalg.LinAlgError as error:
        raise ValueError('covariance must be positive definite') from error
    whitened = np.linalg.solve(chol, d)
    # z=L^T ell; min ell^T Sigma ell = min ||z||^2, A^T z=t.
    z, *_ = np.linalg.lstsq(whitened.T, t, rcond=1e-12)
    residual = np.linalg.norm(whitened.T @ z - t)
    if residual > 1e-10 * max(1., np.linalg.norm(t)):
        raise ValueError('contrast is not estimable at the declared numerical tolerance')
    readout = np.linalg.solve(chol.T, z)
    return readout, float(z @ z)


class EstimabilityChecks(unittest.TestCase):
    """Standard linear-model identities, not a measured precision/power study."""

    @staticmethod
    def example() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = np.array([[.6, 0.], [.4, .6], [0., .4], [0., 0.], [.2, .1]])
        d = np.column_stack((f, np.ones(5)))
        scales = np.array([1., 2., .8, 1.5, 1.2])
        s = .4 ** np.abs(np.arange(5)[:, None] - np.arange(5)[None, :])
        s = scales[:, None] * s * scales[None, :]
        return d, s, np.array([1., -1., 0.])

    def test_colored_noise_solution_matches_two_independent_formulations(self) -> None:
        d, s, t = self.example()
        ell, variance = minimum_variance_readout(d, s, t)
        assert_allclose(d.T @ ell, t, atol=1e-12)
        # Closed-form generalized inverse, independently of the whitened solve.
        inv_sd = np.linalg.solve(s, d)
        inverse = np.linalg.pinv(d.T @ inv_sd, rcond=1e-12)
        assert_allclose(ell, inv_sd @ inverse @ t, atol=1e-12)
        assert_allclose(variance, t @ inverse @ t, atol=1e-12)
        assert_allclose(variance, ell @ s @ ell, atol=1e-12)
        # Independently solve the equality-constrained quadratic KKT equations.
        kkt = np.block([[s, d], [d.T, np.zeros((3, 3))]])
        solution = np.linalg.solve(kkt, np.r_[np.zeros(5), t])
        assert_allclose(ell, solution[:5], atol=1e-12)
        # Ignoring known colored noise is still unbiased here, but less efficient.
        ordinary, _ = minimum_variance_readout(d, np.eye(5), t)
        self.assertGreater(ordinary @ s @ ordinary, variance + 1e-4)

    def test_feasible_perturbations_cannot_reduce_variance(self) -> None:
        d, s, t = self.example()
        ell, variance = minimum_variance_readout(d, s, t)
        _, _, vh = np.linalg.svd(d.T, full_matrices=True)
        null_basis = vh[3:].T
        for coefficients in ([1., 0.], [0., -2.], [.3, -.8]):
            delta = null_basis @ coefficients
            assert_allclose(d.T @ delta, 0., atol=1e-12)
            assert_allclose(ell @ s @ delta, 0., atol=1e-12)
            changed = ell + delta
            assert_allclose(d.T @ changed, t, atol=1e-12)
            assert_allclose(changed @ s @ changed,
                            variance + delta @ s @ delta, atol=1e-12)
            self.assertGreater(changed @ s @ changed, variance)

    def test_redundant_nuisance_does_not_make_every_contrast_unestimable(self) -> None:
        d, s, t = self.example()
        ell, variance = minimum_variance_readout(d, s, t)
        redundant = np.column_stack((d, 2 * d[:, 2]))
        ell2, variance2 = minimum_variance_readout(redundant, s, np.r_[t, 0.])
        assert_allclose(ell2, ell, atol=1e-12)
        assert_allclose(variance2, variance, atol=1e-12)

    def test_unestimable_contrast_is_not_a_zero_variance_estimate(self) -> None:
        d = np.array([[1., 1.], [0., 0.]])
        s, t = np.eye(2), np.array([1., -1.])
        with self.assertRaisesRegex(ValueError, 'not estimable'):
            minimum_variance_readout(d, s, t)
        inverse = np.linalg.pinv(d.T @ d)
        # A blind inverse yields zero even though the desired contrast is not zero.
        assert_allclose(t @ inverse @ t, 0., atol=1e-14)
        assert_allclose(d @ inverse @ t, 0., atol=1e-14)
        self.assertGreater(np.linalg.norm(d.T @ (d @ inverse @ t) - t), 1.)
        # The sum of two indistinguishable columns remains estimable.
        ell, variance = minimum_variance_readout(d, s, np.ones(2))
        assert_allclose(d.T @ ell, np.ones(2), atol=1e-12)
        assert_allclose(variance, 1., atol=1e-12)

    def test_target_shaped_nuisance_destroys_estimability(self) -> None:
        d, s, t = self.example()
        confounded = np.column_stack((d, d[:, 0] - d[:, 1]))
        with self.assertRaisesRegex(ValueError, 'not estimable'):
            minimum_variance_readout(confounded, s, np.r_[t, 0.])

    def test_near_confounded_positive_kernels_have_large_variance(self) -> None:
        previous = 0.
        for epsilon in (1., .1, .01):
            f = np.array([[1., 1.-epsilon], [0., epsilon]])
            self.assertTrue(np.all(f >= 0.))
            assert_allclose(f.sum(axis=0), np.ones(2))
            ell, variance = minimum_variance_readout(f, np.eye(2), [1., -1.])
            assert_allclose(ell, [1., 1.-2./epsilon], atol=1e-10)
            assert_allclose(variance, 1.+(1.-2./epsilon)**2, rtol=1e-11)
            self.assertGreater(variance, previous)
            previous = variance

    def test_input_checks_and_manuscript_scope(self) -> None:
        for d, s, t in (([[1., 0.]], np.eye(2), [1., 0.]),
                        (np.eye(2), np.diag([1., 0.]), [1., -1.]),
                        (np.eye(2), [[1., .1], [0., 1.]], [1., -1.]),
                        (np.eye(2), np.eye(2), [np.nan, -1.])):
            with self.assertRaises(ValueError):
                minimum_variance_readout(d, s, t)

if __name__ == '__main__':
    unittest.main(verbosity=2)
