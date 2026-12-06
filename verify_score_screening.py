#!/usr/bin/env python3
"""Compare probability-box and score-based eligibility at unchanged raw margins.

This is a subsequent exact count-budget audit, not a neural power study.
Thresholds are inherited from the .02 envelope, not tuned to maximize yield.
Requires NumPy and SciPy; does not read or modify frozen scientific evidence.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import itertools
import json
from pathlib import Path
from typing import Callable
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import multinomial

ROOT = Path(__file__).resolve().parent
ARMS = {
    'P-low': (np.array([.2, .4, .4]), 17),
    'Q-high': (np.array([.2, .7, .1]), 97),
}
VISITS = 20
RULES = ('probability_box', 'score_bounds')
# Exact squared thresholds at epsilon=.02, retaining the previous score gaps.
I_LOW_MAX_SQ = 1261 / 1250
I_HIGH_MIN_SQ = 1351 / 1250
U_LOW_MIN_SQ = 4563 / 8_000_000
U_HIGH_MAX_SQ = 1501 / 12_751_250
Selector = Callable[[np.ndarray], np.ndarray]


def checked_counts(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts)
    if (c.ndim < 1 or c.shape[-1] != 3 or c.dtype.kind not in 'iu'
            or np.any(c < 0) or np.any(c > 250)):
        raise ValueError('counts must be nonnegative integer triples, each entry <=250')
    c = c.astype(np.int64)
    if np.any(c.sum(axis=-1) > 250):
        raise ValueError('this finite-budget audit supports at most 250 preceding outcomes')
    return c


def eligibility(counts: np.ndarray, arm: str, rule: str) -> np.ndarray:
    """Evaluate the hypothetical target score using only pre-outcome counts.

    Integer inequalities avoid changing the raw margins through roundoff.
    Outside the declared concentration window, both rules reject the state.
    """
    c = checked_counts(counts)
    if arm not in ARMS or rule not in RULES:
        raise ValueError('unknown arm or eligibility rule')
    p, training = ARMS[arm]
    a = c.sum(axis=-1) + 3
    in_window = (a >= training + 3) & (a < training + 3 + VISITS)
    if rule == 'probability_box':
        center = np.rint(50 * p).astype(np.int64)
        return in_window & (np.max(abs(50 * (c + 1) - a[..., None] * center),
                                   axis=-1) <= a)
    numerator = (a - c[..., 0] - 1) ** 2 + (c[..., 1] + 1) ** 2 + (c[..., 2] + 1) ** 2
    a2 = a * a
    denom_update = a2 * (a + 1) ** 2
    if arm == 'P-low':
        return in_window & (1250 * numerator <= 1261 * a2) & (8_000_000 * numerator >= 4563 * denom_update)
    return in_window & (1250 * numerator >= 1351 * a2) & (12_751_250 * numerator <= 1501 * denom_update)


def count_states(n: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 0 <= n <= 250:
        raise ValueError('n must be an integer in [0,250]')
    return np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)], dtype=np.int64)


def forward_statistics(p: np.ndarray, initial_mass: np.ndarray, n: int,
                       visits: int, selector: Selector) -> tuple[float, float]:
    """Propagate full and no-hit count laws; absorb hits for bookkeeping only.

    The physical sequence continues for the entire fixed budget, including
    rejected trials and trials after a first eligible target. No resampling.
    """
    full = initial_mass.copy()
    no_hit = initial_mass.copy()
    expected = hit_probability = 0.0
    for total in range(n, n + visits):
        states = count_states(total)
        ok = np.zeros(full.shape, dtype=bool)
        ok[states[:, 0], states[:, 1]] = selector(states)
        expected += float(p[0] * np.sum(full * ok))
        hit = p[0] * no_hit * ok
        hit_probability += float(hit.sum())
        next_full = np.zeros((total+2, total+2))
        next_no_hit = np.zeros_like(next_full)
        for old, new in ((full, next_full), (no_hit, next_no_hit)):
            new[1:, :-1] += p[0] * old
            new[:-1, 1:] += p[1] * old
            new[:-1, :-1] += p[2] * old
        next_no_hit[1:, :-1] -= hit
        full, no_hit = next_full, next_no_hit
        if (abs(full.sum()-1) > 2e-11
                or abs(no_hit.sum()+hit_probability-1) > 2e-11):
            raise ArithmeticError('count recursion lost probability mass')
    return expected, hit_probability


@lru_cache(maxsize=None)
def statistics(arm: str, rule: str) -> tuple[float, float]:
    if arm not in ARMS or rule not in RULES:
        raise ValueError('unknown arm or eligibility rule')
    p, training = ARMS[arm]
    states = count_states(training)
    weights = multinomial.pmf(states, training, p)
    assert_allclose(weights.sum(), 1, atol=2e-12, rtol=0)
    mass = np.zeros((training+1, training+1))
    mass[states[:, 0], states[:, 1]] = weights
    return forward_statistics(p, mass, training, VISITS,
                              lambda c: eligibility(c, arm, rule))


def marginal_yield(arm: str, rule: str) -> float:
    """Independent finite-sum check, without propagating a count law."""
    p, training = ARMS[arm]
    total = 0.0
    for n in range(training, training+VISITS):
        states = count_states(n)
        total += float(multinomial.pmf(states, n, p) @ eligibility(states, arm, rule))
    return p[0] * total


def report() -> dict:
    rows = []
    for rule in RULES:
        values = {arm: statistics(arm, rule) for arm in ARMS}
        rows.append({
            'rule': rule,
            'arms': {arm: {'expected_eligible_targets': round(v[0], 10),
                           'probability_at_least_one': round(v[1], 10)}
                     for arm, v in values.items()},
            'probability_both_arms_at_least_one': round(
                values['P-low'][1] * values['Q-high'][1], 10),
        })
    return {
        'scope': 'Exact stationary count acquisition with perfect model-state access; not neural power.',
        'base_paper_revision': '157d0bf9dc3c0f31e38acc9186819dd96f4b0aa4',
        'threshold_source': 'Existing epsilon=.02 box extrema and concentration windows, with no threshold search.',
        'prior': [1, 1, 1],
        'four_context_outcome_cost': 308,
        'test_visits_per_context': VISITS,
        'expected_targets_before_screening_per_context': 4,
        'squared_thresholds': {
            'I_low_max': '1261/1250', 'I_high_min': '1351/1250',
            'U_low_min': '4563/8000000', 'U_high_max': '1501/12751250'},
        'minimum_raw_error_gap': round(np.sqrt(I_HIGH_MIN_SQ)-np.sqrt(I_LOW_MAX_SQ), 10),
        'minimum_raw_update_gap': round(np.sqrt(U_LOW_MIN_SQ)-np.sqrt(U_HIGH_MAX_SQ), 10),
        'paired_yield_assumption': 'Independent P-low and Q-high bank histories; at least one event per arm is not power.',
        'rows': rows,
    }


def outputs() -> dict[Path, str]:
    result = report()
    lines = ['% Generated by verify_score_screening.py; exact event yields, not neural power.',
             r'\newcommand{\ScoreScreeningRows}{%']
    for row in result['rows']:
        label = {'probability_box': 'Probability box', 'score_bounds': 'Direct score bounds'}[row['rule']]
        lo, hi = row['arms']['P-low'], row['arms']['Q-high']
        lines.append(f"{label} & {lo['expected_eligible_targets']:.3f} & {hi['expected_eligible_targets']:.3f} & "
                     f"{100*lo['probability_at_least_one']:.2f} & {100*hi['probability_at_least_one']:.2f} & "
                     f"{100*row['probability_both_arms_at_least_one']:.2f}" + r'\\')
    return {
        ROOT/'generated/score_screening_rows.tex': '\n'.join(lines+['}'])+'\n',
        ROOT/'generated/score_screening_summary.json': json.dumps(result, indent=2)+'\n',
    }


class ScoreScreeningChecks(unittest.TestCase):
    def test_input_validation_and_windows(self) -> None:
        for counts in ([1., 2., 3.], [1, -1, 3], [True, False, True], [1, 2], [251, 0, 0]):
            with self.assertRaises(ValueError):
                eligibility(np.asarray(counts), 'P-low', 'score_bounds')
        for arm, (_, n) in ARMS.items():
            for rule in RULES:
                self.assertFalse(eligibility(count_states(n-1), arm, rule).any())
                self.assertFalse(eligibility(count_states(n+VISITS), arm, rule).any())

    def test_thresholds_are_inherited_not_retuned(self) -> None:
        e = .02
        assert_allclose(I_LOW_MAX_SQ, .96+2.4*e+2*e*e, atol=1e-15)
        assert_allclose(I_HIGH_MIN_SQ, 1.14-3*e+2*e*e, atol=1e-15)
        assert_allclose(U_LOW_MIN_SQ, 1.5*(.8-e)**2/40**2, atol=1e-18)
        assert_allclose(U_HIGH_MAX_SQ, (1.14+3*e+2*e*e)/101**2, atol=1e-18)
        self.assertGreater(I_HIGH_MIN_SQ, I_LOW_MAX_SQ)
        self.assertGreater(U_LOW_MIN_SQ, U_HIGH_MAX_SQ)

    def test_box_containment_at_every_reachable_count_state(self) -> None:
        for arm, (_, training) in ARMS.items():
            additions = 0
            for n in range(training, training+VISITS):
                states = count_states(n)
                box = eligibility(states, arm, 'probability_box')
                score = eligibility(states, arm, 'score_bounds')
                self.assertTrue(np.all(~box | score))
                additions += int(np.sum(score & ~box))
            self.assertGreater(additions, 0)

    def test_integer_rule_matches_direct_posterior_scores(self) -> None:
        for arm, (_, training) in ARMS.items():
            for n in range(training, training+VISITS):
                states = count_states(n)
                a = n+3
                q = (states+1)/a
                post = states+1+np.array([1, 0, 0])
                innovation_sq = np.sum((np.array([1, 0, 0])-q)**2, axis=1)
                update_sq = np.sum((post/(a+1)-q)**2, axis=1)
                if arm == 'P-low':
                    direct = (innovation_sq <= I_LOW_MAX_SQ+1e-14) & (update_sq >= U_LOW_MIN_SQ-1e-16)
                else:
                    direct = (innovation_sq >= I_HIGH_MIN_SQ-1e-14) & (update_sq <= U_HIGH_MAX_SQ+1e-16)
                assert_array_equal(eligibility(states, arm, 'score_bounds'), direct)

    def test_expected_yield_against_independent_marginal_sums(self) -> None:
        for arm in ARMS:
            for rule in RULES:
                expected, first_hit = statistics(arm, rule)
                assert_allclose(expected, marginal_yield(arm, rule), atol=3e-12, rtol=0)
                self.assertLessEqual(first_hit, expected+1e-12)
                self.assertLessEqual(expected, 4+1e-12)
                self.assertTrue(0 <= first_hit <= 1)

    def test_first_hit_against_ordered_future_histories(self) -> None:
        for arm, counts in (('P-low', np.array([3, 7, 7])), ('Q-high', np.array([19, 69, 9]))):
            p, n = ARMS[arm]
            for rule in RULES:
                initial = np.zeros((n+1, n+1)); initial[counts[0], counts[1]] = 1
                expected = first_hit = 0.0
                for sequence in itertools.product(range(3), repeat=4):
                    weight = float(np.prod(p[list(sequence)]))
                    c = counts.copy(); hits = 0
                    for y in sequence:
                        hits += int(eligibility(c, arm, rule) and y == 0)
                        c[y] += 1
                    expected += weight*hits; first_hit += weight*(hits > 0)
                actual = forward_statistics(p, initial, n, 4, lambda c: eligibility(c, arm, rule))
                assert_allclose(actual, [expected, first_hit], atol=1e-13)
                self.assertGreater(first_hit, 0)

    def test_previous_box_yield_and_improvement(self) -> None:
        legacy = {'P-low': (.1249716782, .0971023780), 'Q-high': (.6565708681, .2467760659)}
        for arm in ARMS:
            assert_allclose(statistics(arm, 'probability_box'), legacy[arm], atol=6e-11, rtol=0)
            old, new = statistics(arm, 'probability_box'), statistics(arm, 'score_bounds')
            self.assertGreater(new[0], old[0]); self.assertGreater(new[1], old[1])

    def test_extra_states_do_not_match_subjective_surprise(self) -> None:
        low = np.array([5, 6, 6]); high = np.array([14, 59, 24])
        for arm, c in (('P-low', low), ('Q-high', high)):
            self.assertTrue(eligibility(c, arm, 'score_bounds'))
            self.assertFalse(eligibility(c, arm, 'probability_box'))
        assert_allclose((low[0]+1)/(low.sum()+3), .3)
        assert_allclose((high[0]+1)/(high.sum()+3), .15)
        # Pure surprise can share the error direction in accepted states.
        self.assertGreater(-np.log(.15), -np.log(.3))

    def test_generated_outputs_and_tex_inclusion(self) -> None:
        for path, content in outputs().items():
            self.assertEqual(path.read_text(encoding='utf-8'), content)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-generated', action='store_true')
    args = parser.parse_args()
    if args.write_generated:
        for path, content in outputs().items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ScoreScreeningChecks))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
