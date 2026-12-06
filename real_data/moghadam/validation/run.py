#!/usr/bin/env python3
"""Run the checksum-locked external validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import MODEL_FEATURES, NESTED_COMPARISONS
from .modeling import (
    FoldScore,
    bootstrap_model_deltas,
    bootstrap_pairwise_deltas,
    fit_given_alpha,
    residualized_candidate_correlations,
    score_model,
    select_alpha,
)
from .preprocess import load_dataset
from .provenance import sha256_file, verify_dataset, write_csv, write_json
from .report import (
    exploration_effects,
    make_exploration_figure,
    make_figure,
    make_nested_figure,
    onset_curve,
)


def build_external_validation_conclusion(
    exploration_summary: dict[str, Any],
    recency_comparison: dict[str, Any],
    update_increment: dict[str, Any],
    surprise_increment: dict[str, Any],
    update_vs_surprise: dict[str, Any],
) -> dict[str, Any]:
    """Build every conclusion clause from the frozen numerical results."""
    moved_direction = bool(
        exploration_summary["mean_nuisance_adjusted_difference"] > 0.0
        and exploration_summary["mice_positive"] >= 5
    )
    moved_ci = bool(exploration_summary["bootstrap_ci_low"] > 0.0)
    moved_exact = bool(
        exploration_summary["exact_sign_flip_p_two_sided"] < 0.05
    )
    recency_direction = bool(recency_comparison["mean_delta_log_score"] > 0.0)
    recency_majority = bool(recency_comparison["mice_improved"] >= 4)
    recency_ci = bool(recency_comparison["bootstrap_ci_low"] > 0.0)
    recency_exact = bool(
        recency_comparison["exact_sign_flip_p_two_sided"] < 0.05
    )
    update_adds = bool(update_increment["bootstrap_ci_low"] > 0.0)
    surprise_adds = bool(surprise_increment["bootstrap_ci_low"] > 0.0)
    update_vs_surprise_distinguished = bool(
        update_vs_surprise["bootstrap_ci_low"] > 0.0
        or update_vs_surprise["bootstrap_ci_high"] < 0.0
    )

    if moved_direction:
        moved_text = (
            "The published moved-object direction is reproduced after nuisance "
            "adjustment."
        )
    else:
        moved_text = (
            "The published moved-object direction is not reproduced after nuisance "
            "adjustment."
        )
    if moved_ci and moved_exact:
        moved_text += " Both the mouse bootstrap and exact sign-flip test support it."
    elif moved_ci:
        moved_text += (
            " The mouse bootstrap supports it, but the exact sign-flip test does not."
        )
    elif moved_exact:
        moved_text += (
            " The exact sign-flip test supports it, but the mouse bootstrap does not."
        )
    else:
        moved_text += " Neither mouse-level inferential check supports it."

    if recency_direction and recency_majority:
        recency_text = (
            "The recency model has a positive held-out advantage in most mice."
        )
    elif recency_direction:
        recency_text = (
            "The recency model has a positive mean held-out advantage, but not in "
            "most mice."
        )
    else:
        recency_text = "The recency model has no positive mean held-out advantage."
    if recency_ci and recency_exact:
        recency_text += " Both mouse-level inferential checks support that advantage."
    elif recency_ci:
        recency_text += (
            " The mouse bootstrap supports the advantage, but the exact sign-flip "
            "test does not."
        )
    elif recency_exact:
        recency_text += (
            " The exact sign-flip test supports the advantage, but the mouse "
            "bootstrap does not."
        )
    else:
        recency_text += " Neither mouse-level inferential check supports an advantage."

    additions = []
    additions.append(
        "Update adds detectably beyond recency"
        if update_adds
        else "Update does not add detectably beyond recency"
    )
    additions.append(
        "surprise adds detectably beyond recency"
        if surprise_adds
        else "surprise does not add detectably beyond recency"
    )
    comparison_text = (
        "update is distinguishable from surprise in this design."
        if update_vs_surprise_distinguished
        else "update is not distinguishable from surprise in this design."
    )

    return {
        "moved_object_direction_reproduced": moved_direction,
        "moved_object_bootstrap_ci_excludes_zero": moved_ci,
        "moved_object_exact_sign_flip_p_below_0_05": moved_exact,
        "recency_model_direction_positive": recency_direction,
        "recency_model_mice_majority_improved": recency_majority,
        "recency_model_bootstrap_ci_excludes_zero": recency_ci,
        "recency_exact_sign_flip_p_below_0_05": recency_exact,
        "update_adds_beyond_recency": update_adds,
        "surprise_adds_beyond_recency": surprise_adds,
        "update_distinguished_from_surprise": update_vs_surprise_distinguished,
        "statement": (
            f"{moved_text} {recency_text} "
            f"{additions[0]}; {additions[1]}; {comparison_text}"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=int, default=900)
    arguments = parser.parse_args()

    data_root = arguments.data.resolve()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads(arguments.lock.read_text(encoding="utf-8"))
    verify_dataset(data_root, lock)
    data = load_dataset(data_root, lock, arguments.max_seconds)
    mice = sorted(int(value) for value in data["mouse_id"].unique())
    if mice != [1, 2, 3, 4, 5, 6]:
        raise RuntimeError(f"unexpected mouse IDs: {mice}")

    folds: list[FoldScore] = []
    prediction_frames = []
    for held_out in mice:
        train = data[data["mouse_id"] != held_out].copy()
        test = data[data["mouse_id"] == held_out].copy()
        nuisance_prediction: np.ndarray | None = None
        for model_name, features in MODEL_FEATURES.items():
            alpha = select_alpha(train, features)
            model = fit_given_alpha(train, features, alpha)
            scored = score_model(model, test)
            folds.append(
                FoldScore(
                    held_out_mouse=held_out,
                    model=model_name,
                    ridge_alpha=alpha,
                    rho=model.rho,
                    n_train=len(train),
                    n_test=len(test),
                    log_likelihood=float(scored["log_likelihood"]),
                    mean_log_likelihood=float(scored["mean_log_likelihood"]),
                    innovation_rmse=float(scored["innovation_rmse"]),
                    level_rmse=float(scored["level_rmse"]),
                    level_r2=float(scored["level_r2"]),
                )
            )
            if model_name == "nuisance":
                nuisance_prediction = np.asarray(scored["level_prediction"], dtype=float)
        if nuisance_prediction is None:
            raise AssertionError("nuisance model was not evaluated")
        prediction_frames.append(
            test[
                [
                    "mouse_id",
                    "session_id",
                    "task",
                    "second",
                    "response",
                    "moved_observed",
                    "stationary_observed",
                ]
            ].assign(nuisance_prediction=nuisance_prediction)
        )

    model_rows = bootstrap_model_deltas(folds, "nuisance")
    nested_rows = bootstrap_pairwise_deltas(folds, NESTED_COMPARISONS)
    candidate_names, correlations = residualized_candidate_correlations(data)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    onset_rows = onset_curve(predictions)
    exploration_sessions, exploration_mice, exploration_summary = exploration_effects(
        predictions
    )
    session_rows = []
    for session_id, group in data.groupby("session_id"):
        session_rows.append(
            {
                "session_id": session_id,
                "mouse_id": int(group["mouse_id"].iloc[0]),
                "trial_id": int(group["trial_id"].iloc[0]),
                "task": int(group["task"].iloc[0]),
                "seconds": len(group),
                "moved_exploration_seconds": float(group["moved_observed"].sum()),
                "stationary_exploration_seconds": float(group["stationary_observed"].sum()),
                "moved_bout_weight": float(group["moved"].sum()),
            }
        )
    correlation_rows = [
        {
            "candidate_a": row_name,
            "candidate_b": column_name,
            "correlation": float(correlations[row_index, column_index]),
        }
        for row_index, row_name in enumerate(candidate_names)
        for column_index, column_name in enumerate(candidate_names)
    ]

    write_csv(output / "fold_scores.csv", [score.__dict__ for score in folds])
    write_csv(output / "model_scores.csv", model_rows)
    write_csv(output / "nested_model_scores.csv", nested_rows)
    write_csv(output / "candidate_correlations.csv", correlation_rows)
    write_csv(output / "session_summary.csv", session_rows)
    write_csv(output / "onset_timecourse.csv", onset_rows)
    write_csv(output / "exploration_session_effects.csv", exploration_sessions)
    write_csv(output / "exploration_mouse_effects.csv", exploration_mice)
    top = model_rows[0]
    summary: dict[str, Any] = {
        "schema_version": 1,
        "analysis": "leave_one_mouse_out_feasible_gls",
        "mouse_count": len(mice),
        "session_count": len(session_rows),
        "one_second_sample_count": len(data),
        "response": "within-session z-scored dF/F",
        "candidate_prior": {"changed": 1.0, "familiar": 9.0},
        "environment_recency_tau_seconds": 23.0,
        "distributed_lags_seconds": [0, 1, 2, 3],
        "shift_control_seconds": 30,
        "top_model": top["model"],
        "top_model_mean_delta_log_score": top["mean_delta_log_score"],
        "top_model_bootstrap_ci": [top["bootstrap_ci_low"], top["bootstrap_ci_high"]],
        "top_model_mice_improved": top["mice_improved"],
        "model_scores": model_rows,
        "nested_model_scores": nested_rows,
        "moved_object_reproduction": exploration_summary,
        "maximum_absolute_residualized_candidate_correlation": float(
            np.max(np.abs(correlations - np.eye(len(candidate_names))))
        ),
        "interpretation_boundary": (
            "This retrospective analysis tests held-out predictive decomposition. "
            "It cannot identify gain versus surprise at matched confidence because "
            "the original experiment did not manipulate confidence independently."
        ),
        "dataset_lock_sha256": sha256_file(arguments.lock),
    }
    nested_lookup = {
        (str(row["model"]), str(row["reference"])): row for row in nested_rows
    }
    recency_comparison = nested_lookup[("recency", "nuisance")]
    update_increment = nested_lookup[("update_recency", "recency")]
    surprise_increment = nested_lookup[("surprise_recency", "recency")]
    update_vs_surprise = nested_lookup[("update_recency", "surprise_recency")]
    summary["external_validation_conclusion"] = build_external_validation_conclusion(
        exploration_summary,
        recency_comparison,
        update_increment,
        surprise_increment,
        update_vs_surprise,
    )
    write_json(output / "summary.json", summary)
    make_figure(output, model_rows, folds, candidate_names, correlations, onset_rows)
    make_nested_figure(output, nested_rows, folds)
    make_exploration_figure(output, exploration_mice)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
