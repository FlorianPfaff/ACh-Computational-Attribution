"""Derived time courses and deterministic external-validation figures."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .modeling import FoldScore, paired_group_summary


def onset_curve(predictions: pd.DataFrame, maximum_second: int = 180) -> list[dict[str, Any]]:
    subset = predictions[predictions["second"] <= maximum_second].copy()
    subset["residual"] = subset["response"] - subset["nuisance_prediction"]
    sessions = subset.groupby(["session_id", "task", "second"], as_index=False)["residual"].mean()
    rows = []
    for (task, second), group in sessions.groupby(["task", "second"]):
        values = group["residual"].to_numpy(dtype=float)
        rows.append(
            {
                "task": int(task),
                "second": int(second),
                "mean_speed_adjusted_dfof": float(np.mean(values)),
                "sem_speed_adjusted_dfof": float(
                    np.std(values, ddof=1) / math.sqrt(len(values)) if len(values) > 1 else 0.0
                ),
                "session_count": len(values),
            }
        )
    return rows


def exploration_effects(
    predictions: pd.DataFrame, seed: int = 20260823, draws: int = 20_000
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    test = predictions[predictions["task"] == 1].copy()
    test["residual"] = test["response"] - test["nuisance_prediction"]
    session_rows: list[dict[str, Any]] = []
    for session_id, group in test.groupby("session_id"):
        moved_weight = group["moved_observed"].to_numpy(dtype=float)
        stationary_weight = group["stationary_observed"].to_numpy(dtype=float)
        if moved_weight.sum() <= 0.0 or stationary_weight.sum() <= 0.0:
            continue
        response = group["response"].to_numpy(dtype=float)
        residual = group["residual"].to_numpy(dtype=float)
        moved_raw = float(np.average(response, weights=moved_weight))
        stationary_raw = float(np.average(response, weights=stationary_weight))
        moved_residual = float(np.average(residual, weights=moved_weight))
        stationary_residual = float(np.average(residual, weights=stationary_weight))
        session_rows.append(
            {
                "session_id": session_id,
                "mouse_id": int(group["mouse_id"].iloc[0]),
                "moved_raw_mean": moved_raw,
                "stationary_raw_mean": stationary_raw,
                "raw_difference": moved_raw - stationary_raw,
                "moved_nuisance_adjusted_mean": moved_residual,
                "stationary_nuisance_adjusted_mean": stationary_residual,
                "nuisance_adjusted_difference": moved_residual - stationary_residual,
            }
        )
    session_frame = pd.DataFrame(session_rows)
    mouse_rows = (
        session_frame.groupby("mouse_id", as_index=False)[
            [
                "moved_raw_mean",
                "stationary_raw_mean",
                "raw_difference",
                "moved_nuisance_adjusted_mean",
                "stationary_nuisance_adjusted_mean",
                "nuisance_adjusted_difference",
            ]
        ]
        .mean()
        .to_dict(orient="records")
    )
    differences = np.asarray(
        [float(row["nuisance_adjusted_difference"]) for row in mouse_rows], dtype=float
    )
    inference = paired_group_summary(differences, seed=seed, draws=draws)
    summary = {
        "session_count": len(session_rows),
        "mouse_count": len(mouse_rows),
        "mean_nuisance_adjusted_difference": float(np.mean(differences)),
        "median_nuisance_adjusted_difference": float(np.median(differences)),
        "bootstrap_ci_low": inference["bootstrap_ci_low"],
        "bootstrap_ci_high": inference["bootstrap_ci_high"],
        "bayesian_bootstrap_probability_positive": inference[
            "bayesian_bootstrap_probability_positive"
        ],
        "exact_sign_flip_p_two_sided": inference["exact_sign_flip_p_two_sided"],
        "exact_sign_flip_p_greater": inference["exact_sign_flip_p_greater"],
        "mice_positive": int(np.sum(differences > 0.0)),
    }
    return session_rows, mouse_rows, summary


def make_exploration_figure(output: Path, mouse_rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(mouse_rows).sort_values("mouse_id")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    for _, row in frame.iterrows():
        axes[0].plot(
            [0, 1],
            [row["stationary_nuisance_adjusted_mean"], row["moved_nuisance_adjusted_mean"]],
            marker="o",
            alpha=0.8,
        )
    axes[0].set_xticks([0, 1], ["stationary", "moved"])
    axes[0].set_ylabel("held-out nuisance-adjusted z-scored dF/F")
    axes[0].set_title("Published contrast, one line per mouse")
    axes[1].bar(frame["mouse_id"].astype(str), frame["nuisance_adjusted_difference"])
    axes[1].axhline(0.0, linewidth=1.0)
    axes[1].set_xlabel("mouse")
    axes[1].set_ylabel("moved minus stationary")
    axes[1].set_title("Mouse-level moved-object contrast")
    fig.tight_layout()
    fig.savefig(output / "exploration_reproduction.pdf", bbox_inches="tight")
    fig.savefig(output / "exploration_reproduction.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_nested_figure(
    output: Path,
    nested_rows: list[dict[str, Any]],
    folds: list[FoldScore],
) -> None:
    """Plot prespecified incremental comparisons rather than only top-model ranks."""

    frame = pd.DataFrame(nested_rows)
    labels = [f"{row.model} vs {row.reference}" for row in frame.itertuples()]
    means = frame["mean_delta_log_score"].to_numpy(dtype=float)
    lower = means - frame["bootstrap_ci_low"].to_numpy(dtype=float)
    upper = frame["bootstrap_ci_high"].to_numpy(dtype=float) - means
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    axes[0].barh(labels, means, xerr=np.vstack((lower, upper)), capsize=3)
    axes[0].axvline(0.0, linewidth=1.0)
    axes[0].set_xlabel("held-out mean log-score difference / second")
    axes[0].set_title("Prespecified nested comparisons")

    fold_frame = pd.DataFrame([score.__dict__ for score in folds])
    pivot = fold_frame.pivot(
        index="held_out_mouse", columns="model", values="mean_log_likelihood"
    )
    for model in ("recency", "surprise_recency", "update_recency"):
        axes[1].plot(
            pivot.index,
            pivot[model] - pivot["nuisance"],
            marker="o",
            label=model,
        )
    axes[1].axhline(0.0, linewidth=1.0)
    axes[1].set_xlabel("held-out mouse")
    axes[1].set_ylabel("log-score improvement / second")
    axes[1].set_title("Recency-family models are nearly coincident")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "nested_model_comparisons.pdf", bbox_inches="tight")
    fig.savefig(output / "nested_model_comparisons.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figure(
    output: Path,
    model_rows: list[dict[str, Any]],
    folds: list[FoldScore],
    candidate_names: list[str],
    correlations: np.ndarray,
    onset_rows: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    rows = [row for row in model_rows if row["model"] != "nuisance"]
    names = [str(row["model"]) for row in rows]
    means = np.asarray([float(row["mean_delta_log_score"]) for row in rows])
    lower = means - np.asarray([float(row["bootstrap_ci_low"]) for row in rows])
    upper = np.asarray([float(row["bootstrap_ci_high"]) for row in rows]) - means
    order = np.argsort(means)
    axes[0, 0].barh(
        np.asarray(names)[order],
        means[order],
        xerr=np.vstack((lower[order], upper[order])),
        capsize=3,
    )
    axes[0, 0].axvline(0.0, linewidth=1.0)
    axes[0, 0].set_xlabel("held-out mean log-score improvement / second")
    axes[0, 0].set_title("Leave-one-mouse-out model comparison")

    fold_frame = pd.DataFrame([score.__dict__ for score in folds])
    pivot = fold_frame.pivot(index="held_out_mouse", columns="model", values="mean_log_likelihood")
    selected = (
        "binary_novelty",
        "surprise",
        "update",
        "recency",
        "binary_recency",
        "surprise_recency",
        "update_recency",
    )
    for model in selected:
        axes[0, 1].plot(pivot.index, pivot[model] - pivot["nuisance"], marker="o", label=model)
    axes[0, 1].axhline(0.0, linewidth=1.0)
    axes[0, 1].set_xlabel("held-out mouse")
    axes[0, 1].set_ylabel("log-score improvement / second")
    axes[0, 1].set_title("Mouse-level external validation")
    axes[0, 1].legend(fontsize=7, ncol=2)

    image = axes[1, 0].imshow(correlations, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axes[1, 0].set_xticks(range(len(candidate_names)), candidate_names, rotation=35, ha="right")
    axes[1, 0].set_yticks(range(len(candidate_names)), candidate_names)
    axes[1, 0].set_title("Candidate correlations after nuisance residualization")
    fig.colorbar(image, ax=axes[1, 0], fraction=0.046)

    onset = pd.DataFrame(onset_rows)
    for task, label in ((0, "sample"), (1, "test")):
        group = onset[onset["task"] == task]
        axes[1, 1].plot(group["second"], group["mean_speed_adjusted_dfof"], label=label)
        axes[1, 1].fill_between(
            group["second"],
            group["mean_speed_adjusted_dfof"] - group["sem_speed_adjusted_dfof"],
            group["mean_speed_adjusted_dfof"] + group["sem_speed_adjusted_dfof"],
            alpha=0.2,
        )
    axes[1, 1].axhline(0.0, linewidth=1.0)
    axes[1, 1].set_xlabel("seconds after maze onset")
    axes[1, 1].set_ylabel("nuisance-adjusted z-scored dF/F")
    axes[1, 1].set_title("Session-onset residual dynamics")
    axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(output / "external_validation.pdf", bbox_inches="tight")
    fig.savefig(output / "external_validation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
