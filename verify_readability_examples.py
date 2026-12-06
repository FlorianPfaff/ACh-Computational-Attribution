#!/usr/bin/env python3
"""Check the explanatory examples added for neuroscience readers.

These are arithmetic and manuscript-consistency checks, not a new experiment,
an animal parameter-recovery study, or a rerun of the frozen simulations.
"""
from pathlib import Path
import re
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import digamma, gammaln

ROOT = Path(__file__).resolve().parent


class ReadabilityExampleChecks(unittest.TestCase):
    def test_prior_counts_and_equal_predictions(self):
        prior = np.ones(3)
        for counts, expected, n in (([3, 7, 7], [4, 8, 8], 17),
                                    ([19, 39, 39], [20, 40, 40], 97)):
            alpha = prior + counts
            assert_allclose(alpha, expected)
            self.assertEqual(sum(counts), n)
            assert_allclose(alpha / alpha.sum(), [.2, .4, .4])
            self.assertEqual(alpha.sum(), n + 3)
        low_var = .2 * .8 / 21
        high_var = .2 * .8 / 101
        self.assertLess(high_var, low_var)

    def test_target_update_and_percentage_points(self):
        target = np.array([1., 0., 0.])
        for alpha, target_percent, change_pp in (([4, 8, 8], '23.81', '3.81'),
                                                 ([20, 40, 40], '20.79', '0.79')):
            alpha = np.array(alpha, dtype=float)
            a = alpha.sum()
            p = alpha / a
            posterior = alpha + target
            next_p = posterior / posterior.sum()
            assert_allclose(next_p, (1 - 1/(a+1))*p + target/(a+1))
            assert_allclose(next_p - p, (target-p)/(a+1))
            self.assertEqual(f'{100*next_p[0]:.2f}', target_percent)
            self.assertEqual(f'{100*(next_p[0]-p[0]):.2f}', change_pp)
            self.assertGreater(np.linalg.norm(next_p-p), next_p[0]-p[0])
        assert_allclose(target - np.array([.2, .4, .4]), [.8, -.4, -.4])

    def test_same_surprise_different_information_gain(self):
        p = np.array([.2, .4, .4])
        information = []
        for a in (20, 100):
            alpha = a*p
            post = alpha + [1., 0., 0.]
            general_kl = (gammaln(post.sum()) - gammaln(post).sum()
                          - gammaln(alpha.sum()) + gammaln(alpha).sum()
                          + np.dot(post-alpha, digamma(post)-digamma(post.sum())))
            simplified = -np.log(p[0]) + digamma(a*p[0]+1) - digamma(a+1)
            assert_allclose(general_kl, simplified, atol=1e-12)
            self.assertGreater(general_kl, 0.)
            information.append(general_kl)
        self.assertGreater(information[0], information[1])

    def test_animal_layout_and_opposite_scores(self):
        p, q = np.array([.2, .4, .4]), np.array([.2, .7, .1])
        target = np.array([1., 0., 0.])
        self.assertEqual(p[0], q[0])
        self.assertGreater(np.linalg.norm(target-q), np.linalg.norm(target-p))
        self.assertLess(np.linalg.norm(target-q)/101, np.linalg.norm(target-p)/21)
        for dist in (p, q):
            assert_allclose(dist.sum(), 1.)
        self.assertEqual(3*960, 2880)

if __name__ == '__main__':
    unittest.main(verbosity=2)
