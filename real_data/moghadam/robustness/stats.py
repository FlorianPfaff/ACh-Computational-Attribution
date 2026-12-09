"""Small-sample statistics used by the Moghadam robustness audit."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
from scipy import stats

Statistic = Callable[[np.ndarray], float]


def exact_sign_flip_p(values: np.ndarray, statistic: Statistic) -> float:
    observed = abs(float(statistic(values)))
    hits = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        total += 1
        value = abs(float(statistic(values * np.asarray(signs, dtype=float))))
        hits += int(value >= observed - 1e-15)
    return hits / total


def huber_location(values: np.ndarray, c: float = 1.345) -> float:
    location = float(np.median(values))
    scale = float(stats.median_abs_deviation(values, scale="normal"))
    if scale <= 1e-12:
        return location
    for _ in range(100):
        residual = (values - location) / scale
        weights = np.ones_like(residual)
        mask = np.abs(residual) > c
        weights[mask] = c / np.abs(residual[mask])
        updated = float(np.sum(weights * values) / np.sum(weights))
        if abs(updated - location) < 1e-12:
            return updated
        location = updated
    return location


def bayesian_location_grid(
    values: np.ndarray,
    prior_mean_sd: float,
    prior_sigma_sd: float = 0.75,
) -> dict[str, float]:
    means = np.linspace(-1.5, 1.75, 1301)
    sigmas = np.geomspace(0.03, 2.0, 360)
    error = ((values[None, None, :] - means[None, :, None]) ** 2).sum(axis=2)
    sigma = sigmas[:, None]
    log_posterior = -len(values) * np.log(sigma) - error / (2.0 * sigma**2)
    log_posterior += -0.5 * (means[None, :] / prior_mean_sd) ** 2 - math.log(
        prior_mean_sd
    )
    log_posterior += (
        -0.5 * (sigma / prior_sigma_sd) ** 2
        + math.log(2.0)
        - math.log(prior_sigma_sd)
    )
    log_posterior -= float(np.max(log_posterior))
    posterior = (
        np.exp(log_posterior)
        * np.gradient(means)[None, :]
        * np.gradient(sigmas)[:, None]
    )
    posterior /= float(np.sum(posterior))
    marginal = np.sum(posterior, axis=0)
    cumulative = np.cumsum(marginal)

    def quantile(probability: float) -> float:
        return float(np.interp(probability, cumulative, means))

    return {
        "prior_mean_sd": prior_mean_sd,
        "posterior_mean": float(np.sum(marginal * means)),
        "posterior_median": quantile(0.5),
        "ci95_low": quantile(0.025),
        "ci95_high": quantile(0.975),
        "probability_mean_gt_zero": float(np.sum(marginal[means > 0.0])),
        "probability_mean_gt_0_1": float(np.sum(marginal[means > 0.1])),
    }


def t_test_power(
    n_mice: int,
    standardized_effect: float,
    alpha: float = 0.05,
) -> float:
    degrees = n_mice - 1
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees))
    noncentrality = standardized_effect * math.sqrt(n_mice)
    # By symmetry, F(-c; df, ncp) = S(c; df, -ncp).  Computing both
    # tails with survival functions avoids SciPy noncentral-t tail NaNs.
    return float(
        stats.nct.sf(critical, degrees, -noncentrality)
        + stats.nct.sf(critical, degrees, noncentrality)
    )


def required_n(standardized_effect: float, target_power: float) -> int | None:
    return next(
        (
            n_mice
            for n_mice in range(3, 501)
            if t_test_power(n_mice, standardized_effect) >= target_power
        ),
        None,
    )


def sign_test_power(
    n_mice: int,
    positive_probability: float,
    alpha: float = 0.05,
) -> float:
    power = 0.0
    for positive in range(n_mice + 1):
        probability = min(
            1.0,
            2.0
            * min(
                stats.binom.cdf(positive, n_mice, 0.5),
                stats.binom.sf(positive - 1, n_mice, 0.5),
            ),
        )
        if probability <= alpha + 1e-14:
            power += float(stats.binom.pmf(positive, n_mice, positive_probability))
    return power
