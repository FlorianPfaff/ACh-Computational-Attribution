"""Leave-one-mouse-out feasible-GLS model comparison."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .constants import BASE_FEATURES, CANDIDATE_COLUMNS, RIDGE_GRID


@dataclass(frozen=True)
class FittedModel:
    feature_names: tuple[str, ...]
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    rho: float
    innovation_variance: float
    ridge_alpha: float


@dataclass(frozen=True)
class FoldScore:
    held_out_mouse: int
    model: str
    ridge_alpha: float
    rho: float
    n_train: int
    n_test: int
    log_likelihood: float
    mean_log_likelihood: float
    innovation_rmse: float
    level_rmse: float
    level_r2: float


def standardized_design(
    frame: pd.DataFrame,
    feature_names: tuple[str, ...],
    means: np.ndarray | None = None,
    scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = frame.loc[:, feature_names].to_numpy(dtype=float)
    if means is None:
        means = np.mean(values, axis=0)
    if scales is None:
        scales = np.std(values, axis=0)
    scales = np.where(scales > 1e-10, scales, 1.0)
    standardized = (values - means) / scales
    return np.column_stack((np.ones(len(frame)), standardized)), means, scales


def ridge_solution(design: np.ndarray, response: np.ndarray, alpha: float) -> np.ndarray:
    gram = design.T @ design
    penalty = np.eye(gram.shape[0]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ response)


def ar1_rho(residuals: np.ndarray, sessions: np.ndarray) -> float:
    numerator = 0.0
    denominator = 0.0
    for session in np.unique(sessions):
        values = residuals[sessions == session]
        if len(values) >= 2:
            numerator += float(np.dot(values[1:], values[:-1]))
            denominator += float(np.dot(values[:-1], values[:-1]))
    if denominator <= 1e-12:
        return 0.0
    return float(np.clip(numerator / denominator, -0.95, 0.95))


def ar_transform(
    design: np.ndarray,
    response: np.ndarray,
    sessions: np.ndarray,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    transformed_design = np.empty_like(design)
    transformed_response = np.empty_like(response)
    first_scale = math.sqrt(max(1.0 - rho**2, 1e-6))
    for session in np.unique(sessions):
        indices = np.flatnonzero(sessions == session)
        transformed_design[indices[0]] = first_scale * design[indices[0]]
        transformed_response[indices[0]] = first_scale * response[indices[0]]
        if len(indices) > 1:
            transformed_design[indices[1:]] = design[indices[1:]] - rho * design[indices[:-1]]
            transformed_response[indices[1:]] = response[indices[1:]] - rho * response[indices[:-1]]
    return transformed_design, transformed_response


def fit_given_alpha(
    frame: pd.DataFrame, feature_names: tuple[str, ...], alpha: float
) -> FittedModel:
    response = frame["response"].to_numpy(dtype=float)
    sessions = frame["session_id"].to_numpy(dtype=str)
    design, means, scales = standardized_design(frame, feature_names)
    initial = ridge_solution(design, response, alpha)
    rho = ar1_rho(response - design @ initial, sessions)
    transformed_design, transformed_response = ar_transform(design, response, sessions, rho)
    coefficients = ridge_solution(transformed_design, transformed_response, alpha)
    innovations = transformed_response - transformed_design @ coefficients
    degrees = max(len(innovations) - len(coefficients), 1)
    variance = max(float(np.dot(innovations, innovations) / degrees), 1e-8)
    return FittedModel(feature_names, means, scales, coefficients, rho, variance, alpha)


def score_model(model: FittedModel, frame: pd.DataFrame) -> dict[str, float | np.ndarray]:
    response = frame["response"].to_numpy(dtype=float)
    sessions = frame["session_id"].to_numpy(dtype=str)
    design, _, _ = standardized_design(frame, model.feature_names, model.means, model.scales)
    level_prediction = design @ model.coefficients
    transformed_design, transformed_response = ar_transform(design, response, sessions, model.rho)
    innovation_residual = transformed_response - transformed_design @ model.coefficients
    variance = model.innovation_variance
    log_terms = -0.5 * (np.log(2.0 * np.pi * variance) + innovation_residual**2 / variance)
    level_residual = response - level_prediction
    denominator = float(np.sum((response - np.mean(response)) ** 2))
    return {
        "log_likelihood": float(np.sum(log_terms)),
        "mean_log_likelihood": float(np.mean(log_terms)),
        "innovation_rmse": float(np.sqrt(np.mean(innovation_residual**2))),
        "level_rmse": float(np.sqrt(np.mean(level_residual**2))),
        "level_r2": 1.0 - float(np.dot(level_residual, level_residual)) / denominator,
        "level_prediction": level_prediction,
    }


def select_alpha(frame: pd.DataFrame, feature_names: tuple[str, ...]) -> float:
    mice = sorted(int(value) for value in frame["mouse_id"].unique())
    if len(mice) < 3:
        return 1.0
    scores = {alpha: [] for alpha in RIDGE_GRID}
    for held_out in mice:
        train = frame[frame["mouse_id"] != held_out]
        validation = frame[frame["mouse_id"] == held_out]
        for alpha in RIDGE_GRID:
            model = fit_given_alpha(train, feature_names, alpha)
            scores[alpha].append(float(score_model(model, validation)["mean_log_likelihood"]))
    return max(RIDGE_GRID, key=lambda alpha: (float(np.mean(scores[alpha])), -alpha))


def residualized_candidate_correlations(frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    base, _, _ = standardized_design(frame, BASE_FEATURES)
    candidates = frame.loc[:, CANDIDATE_COLUMNS].to_numpy(dtype=float)
    residuals = []
    for index in range(candidates.shape[1]):
        coefficient, *_ = np.linalg.lstsq(base, candidates[:, index], rcond=None)
        residual = candidates[:, index] - base @ coefficient
        standard = float(np.std(residual))
        residuals.append(residual / standard if standard > 1e-12 else residual)
    matrix = np.column_stack(residuals)
    return list(CANDIDATE_COLUMNS), np.corrcoef(matrix, rowvar=False)


def exact_sign_flip_pvalues(deltas: np.ndarray) -> tuple[float, float]:
    """Return exact two-sided and positive-direction sign-flip p-values.

    The test treats the mouse-level paired differences as exchangeable under
    independent sign reversal. It is deliberately reported alongside, rather
    than replaced by, the mouse bootstrap because only six animals are
    available in the external dataset.
    """

    values = np.asarray(deltas, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("deltas must be a non-empty finite vector")
    if values.size > 20:
        raise ValueError("exact sign-flip enumeration is limited to 20 groups")
    observed = float(np.mean(values))
    null = np.asarray(
        [
            float(np.mean(values * np.asarray(signs)))
            for signs in product((-1.0, 1.0), repeat=len(values))
        ],
        dtype=float,
    )
    tolerance = 32.0 * np.finfo(float).eps * max(1.0, abs(observed))
    two_sided = float(np.mean(np.abs(null) >= abs(observed) - tolerance))
    greater = float(np.mean(null >= observed - tolerance))
    return two_sided, greater


def paired_group_summary(
    deltas: np.ndarray,
    *,
    seed: int,
    draws: int = 20_000,
) -> dict[str, Any]:
    """Summarize paired group-level differences without asymptotic inference."""

    values = np.asarray(deltas, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("deltas must be a non-empty finite vector")
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(draws, dtype=float)
    for index in range(draws):
        selection = rng.integers(0, len(values), size=len(values))
        bootstrap[index] = float(np.mean(values[selection]))
    bayesian_weights = rng.dirichlet(np.ones(len(values)), size=draws)
    bayesian_means = bayesian_weights @ values
    sign_flip_two_sided, sign_flip_greater = exact_sign_flip_pvalues(values)
    return {
        "mean_delta_log_score": float(np.mean(values)),
        "median_mouse_delta": float(np.median(values)),
        "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
        "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
        "bayesian_bootstrap_probability_positive": float(np.mean(bayesian_means > 0.0)),
        "exact_sign_flip_p_two_sided": sign_flip_two_sided,
        "exact_sign_flip_p_greater": sign_flip_greater,
        "mice_improved": int(np.sum(values > 0.0)),
        "mouse_count": len(values),
    }


def bootstrap_model_deltas(
    folds: list[FoldScore], baseline: str, seed: int = 20260822, draws: int = 20_000
) -> list[dict[str, Any]]:
    table = pd.DataFrame([score.__dict__ for score in folds])
    pivot = table.pivot(index="held_out_mouse", columns="model", values="mean_log_likelihood")
    rows = []
    for model_index, model in enumerate(pivot.columns):
        deltas = (pivot[model] - pivot[baseline]).to_numpy(dtype=float)
        rows.append(
            {
                "model": model,
                **paired_group_summary(
                    deltas, seed=seed + 10_007 * model_index, draws=draws
                ),
            }
        )
    return sorted(rows, key=lambda row: float(row["mean_delta_log_score"]), reverse=True)


def bootstrap_pairwise_deltas(
    folds: list[FoldScore],
    comparisons: tuple[tuple[str, str], ...],
    seed: int = 20260824,
    draws: int = 20_000,
) -> list[dict[str, Any]]:
    """Bootstrap prespecified nested model-score differences over mice."""

    table = pd.DataFrame([score.__dict__ for score in folds])
    pivot = table.pivot(index="held_out_mouse", columns="model", values="mean_log_likelihood")
    rows: list[dict[str, Any]] = []
    for comparison_index, (model, reference) in enumerate(comparisons):
        if model not in pivot or reference not in pivot:
            raise KeyError(f"missing pairwise comparison model: {model} versus {reference}")
        deltas = (pivot[model] - pivot[reference]).to_numpy(dtype=float)
        rows.append(
            {
                "model": model,
                "reference": reference,
                **paired_group_summary(
                    deltas, seed=seed + 10_007 * comparison_index, draws=draws
                ),
            }
        )
    return rows
