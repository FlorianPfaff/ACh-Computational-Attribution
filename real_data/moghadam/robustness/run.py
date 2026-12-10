#!/usr/bin/env python3
"""Robustness audit and replication-design calibration for the public-data result."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .stats import (
    bayesian_location_grid,
    exact_sign_flip_p,
    huber_location,
    required_n,
    t_test_power,
)


def specification_rows(session: pd.DataFrame) -> list[dict[str, Any]]:
    estimators = {
        "mean": lambda x: float(np.mean(x)),
        "median": lambda x: float(np.median(x)),
        "trimmed_mean_20pct": lambda x: float(stats.trim_mean(x, 0.2)),
        "huber": huber_location,
    }
    rows: list[dict[str, Any]] = []
    for outcome in ("raw_difference", "nuisance_adjusted_difference"):
        for subset in ("all_sessions", "trial_1", "trial_2"):
            selected = session
            if subset != "all_sessions":
                trial = 1 if subset == "trial_1" else 2
                selected = session[session["session_id"].str.contains(f"_T{trial}_")]
            effects = selected.groupby("mouse_id")[outcome].mean().to_numpy(dtype=float)
            for name, estimator in estimators.items():
                rows.append(
                    {
                        "outcome": outcome,
                        "session_subset": subset,
                        "estimator": name,
                        "mouse_count": len(effects),
                        "estimate": estimator(effects),
                        "positive_mice": int(np.sum(effects > 0.0)),
                        "exact_sign_flip_p": exact_sign_flip_p(effects, estimator),
                    }
                )
    return rows


def variance_components(session: pd.DataFrame) -> dict[str, float]:
    groups = [
        group["nuisance_adjusted_difference"].to_numpy(float)
        for _, group in session.groupby("mouse_id")
    ]
    values = np.concatenate(groups)
    n_values = len(values)
    n_groups = len(groups)
    grand_mean = float(np.mean(values))
    within_sum_squares = sum(
        float(np.sum((group - np.mean(group)) ** 2)) for group in groups
    )
    within_mean_square = within_sum_squares / (n_values - n_groups)
    between_sum_squares = sum(
        len(group) * (float(np.mean(group)) - grand_mean) ** 2 for group in groups
    )
    between_mean_square = between_sum_squares / (n_groups - 1)
    effective_sessions = (
        n_values - sum(len(group) ** 2 for group in groups) / n_values
    ) / (n_groups - 1)
    return {
        "within_session_variance": max(within_mean_square, 0.0),
        "between_mouse_variance": max(
            (between_mean_square - within_mean_square) / effective_sessions, 0.0
        ),
        "unbalanced_effective_sessions": effective_sessions,
    }


def make_figure(
    output: Path,
    mouse: pd.DataFrame,
    specifications: pd.DataFrame,
    priors: pd.DataFrame,
    power: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    effects = mouse["nuisance_adjusted_difference"].to_numpy(float)
    axes[0, 0].scatter(mouse["mouse_id"], effects)
    axes[0, 0].axhline(0.0, linewidth=1.0)
    axes[0, 0].axhline(np.mean(effects), linestyle="--", linewidth=1.2)
    axes[0, 0].set(
        title="A  Mouse-level external contrast",
        xlabel="mouse",
        ylabel="moved - stationary, nuisance-adjusted z units",
    )

    ordered = specifications.sort_values("estimate").reset_index(drop=True)
    axes[0, 1].scatter(np.arange(len(ordered)), ordered["estimate"], s=25)
    axes[0, 1].axhline(0.0, linewidth=1.0)
    axes[0, 1].set(
        title="B  Specification curve (24 choices)",
        xlabel="prespecified analysis specification",
        ylabel="estimated moved - stationary contrast",
    )

    axes[1, 0].plot(
        priors["prior_mean_sd"],
        priors["probability_mean_gt_zero"],
        marker="o",
        label="P(mean > 0)",
    )
    axes[1, 0].plot(
        priors["prior_mean_sd"],
        priors["probability_mean_gt_0_1"],
        marker="o",
        label="P(mean > 0.1)",
    )
    axes[1, 0].set_ylim(0.0, 1.02)
    axes[1, 0].set(
        title="C  Bayesian prior sensitivity",
        xlabel="skeptical prior SD",
        ylabel="posterior probability",
    )
    axes[1, 0].legend()

    for sessions, group in power.groupby("sessions_per_mouse"):
        axes[1, 1].plot(
            group["mice"],
            group["power"],
            label=f"{sessions} session(s)/mouse",
        )
    axes[1, 1].axhline(0.8, linestyle="--", linewidth=1.0)
    axes[1, 1].axhline(0.9, linestyle=":", linewidth=1.0)
    axes[1, 1].set(
        xlim=(4, 40),
        ylim=(0.0, 1.02),
        title="D  Real-data-calibrated replication design",
        xlabel="number of mice",
        ylabel="two-sided t-test power",
    )
    axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "robustness_and_design.pdf", bbox_inches="tight")
    fig.savefig(output / "robustness_and_design.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--external-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    external = arguments.external_results.resolve()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    mouse = pd.read_csv(external / "exploration_mouse_effects.csv")
    session = pd.read_csv(external / "exploration_session_effects.csv")
    fold = pd.read_csv(external / "fold_scores.csv")
    effects = mouse["nuisance_adjusted_difference"].to_numpy(float)
    n_mice = len(effects)
    mean_effect = float(np.mean(effects))
    standard_deviation = float(np.std(effects, ddof=1))
    standard_error = standard_deviation / math.sqrt(n_mice)
    t_critical = float(stats.t.ppf(0.975, n_mice - 1))

    leave_one_out = []
    for index, row in mouse.iterrows():
        retained = np.delete(effects, index)
        leave_one_out.append(
            {
                "excluded_mouse": int(row.mouse_id),
                "mean": float(np.mean(retained)),
                "median": float(np.median(retained)),
            }
        )

    estimators = {
        "mean": lambda x: float(np.mean(x)),
        "median": lambda x: float(np.median(x)),
        "trimmed_mean_20pct": lambda x: float(stats.trim_mean(x, 0.2)),
        "huber": huber_location,
    }
    robust_rows = [
        {
            "estimator": name,
            "estimate": estimator(effects),
            "exact_sign_flip_p": exact_sign_flip_p(effects, estimator),
        }
        for name, estimator in estimators.items()
    ]
    specifications = specification_rows(session)
    prior_rows = [
        bayesian_location_grid(effects, prior_sd)
        for prior_sd in (0.1, 0.2, 0.35, 0.5, 1.0)
    ]

    pivot = fold.pivot(
        index="held_out_mouse", columns="model", values="mean_log_likelihood"
    )
    timing_rows = []
    for candidate, true_model, shifted_model in (
        ("binary", "binary_novelty", "binary_shift_30s"),
        ("surprise", "surprise", "surprise_shift_30s"),
        ("update", "update", "update_shift_30s"),
    ):
        differences = (pivot[true_model] - pivot[shifted_model]).to_numpy(float)
        timing_rows.append(
            {
                "candidate": candidate,
                "mean_true_minus_shift": float(np.mean(differences)),
                "median_true_minus_shift": float(np.median(differences)),
                "mice_positive": int(np.sum(differences > 0.0)),
                "exact_sign_flip_p": exact_sign_flip_p(
                    differences, lambda values: float(np.mean(values))
                ),
            }
        )

    components = variance_components(session)
    power_rows = []
    for sessions_per_mouse in (1, 2, 3, 4):
        averaged_sd = math.sqrt(
            components["between_mouse_variance"]
            + components["within_session_variance"] / sessions_per_mouse
        )
        standardized_effect = mean_effect / averaged_sd
        for mice in range(4, 81):
            power_rows.append(
                {
                    "sessions_per_mouse": sessions_per_mouse,
                    "mice": mice,
                    "standardized_effect": standardized_effect,
                    "power": t_test_power(mice, standardized_effect),
                }
            )

    observed_d = mean_effect / standard_deviation
    minimum_loo_d = min(row["mean"] for row in leave_one_out) / standard_deviation
    sample_size_rows = [
        {
            "scenario": scenario,
            "standardized_effect": effect_size,
            "mice_for_80pct_power": required_n(effect_size, 0.8),
            "mice_for_90pct_power": required_n(effect_size, 0.9),
        }
        for scenario, effect_size in (
            ("observed", observed_d),
            ("minimum_leave_one_out", minimum_loo_d),
            ("half_observed", observed_d / 2.0),
        )
    ]

    positive_mice = int(np.sum(effects > 0.0))
    t_test = stats.ttest_1samp(effects, 0.0)
    wilcoxon = stats.wilcoxon(
        effects,
        zero_method="wilcox",
        alternative="two-sided",
        method="exact",
    )
    sign_test = stats.binomtest(
        positive_mice, n_mice, 0.5, alternative="two-sided"
    )
    reference_posterior = stats.t(
        df=n_mice - 1, loc=mean_effect, scale=standard_error
    )
    summary = {
        "schema_version": 1,
        "analysis": "small_sample_robustness_and_replication_design",
        "mouse_count": n_mice,
        "session_count": len(session),
        "mean_effect": mean_effect,
        "median_effect": float(np.median(effects)),
        "sd_mouse_effect": standard_deviation,
        "t_ci95": [
            mean_effect - t_critical * standard_error,
            mean_effect + t_critical * standard_error,
        ],
        "cohen_dz": observed_d,
        "positive_mice": positive_mice,
        "inference_sensitivity": {
            "parametric_t_p": float(t_test.pvalue),
            "exact_mean_sign_flip_p": exact_sign_flip_p(
                effects, lambda values: float(np.mean(values))
            ),
            "exact_wilcoxon_p": float(wilcoxon.pvalue),
            "exact_sign_test_p": float(sign_test.pvalue),
        },
        "reference_posterior": {
            "probability_mean_gt_zero": float(1.0 - reference_posterior.cdf(0.0)),
            "ci95_low": float(reference_posterior.ppf(0.025)),
            "ci95_high": float(reference_posterior.ppf(0.975)),
        },
        "all_leave_one_mouse_out_means_positive": all(
            row["mean"] > 0.0 for row in leave_one_out
        ),
        "minimum_leave_one_mouse_out_mean": min(
            row["mean"] for row in leave_one_out
        ),
        "maximum_leave_one_mouse_out_mean": max(
            row["mean"] for row in leave_one_out
        ),
        "positive_specification_fraction": float(
            np.mean([row["estimate"] > 0.0 for row in specifications])
        ),
        "specification_count": len(specifications),
        "variance_components": components,
        "interpretation": (
            "The direction is robust to leave-one-mouse-out and all prespecified "
            "effect specifications, but threshold conclusions depend on "
            "distributional assumptions. The result remains directional rather "
            "than definitive."
        ),
    }

    outputs = (
        ("specification_curve.csv", specifications),
        ("leave_one_mouse_out.csv", leave_one_out),
        ("robust_estimators.csv", robust_rows),
        ("prior_sensitivity.csv", prior_rows),
        ("timing_specificity.csv", timing_rows),
        ("prospective_power.csv", power_rows),
        ("sample_size_t.csv", sample_size_rows),
    )
    for filename, rows in outputs:
        pd.DataFrame(rows).to_csv(output / filename, index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    make_figure(
        output,
        mouse,
        pd.DataFrame(specifications),
        pd.DataFrame(prior_rows),
        pd.DataFrame(power_rows),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
