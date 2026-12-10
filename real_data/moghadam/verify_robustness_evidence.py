#!/usr/bin/env python3
"""Verify the corrected compact Moghadam robustness freeze."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path

try:
    from real_data.moghadam.verify_evidence import (
        require_sha256,
        verify_dataset_lock_provenance,
    )
except ModuleNotFoundError:  # Direct-script execution from the repository root.
    from verify_evidence import (  # type: ignore[no-redef]
        require_sha256,
        verify_dataset_lock_provenance,
    )

EXPECTED_FILES = {
    "FREEZE_MANIFEST.json",
    "INPUT_SHA256SUMS.csv",
    "README.md",
    "RUN_LOG.txt",
    "leave_one_mouse_out.csv",
    "prior_sensitivity.csv",
    "prospective_power.csv",
    "robust_estimators.csv",
    "robustness_and_design.pdf",
    "robustness_and_design.png",
    "sample_size_t.csv",
    "specification_curve.csv",
    "summary.json",
    "timing_specificity.csv",
}

OMITTED_LOCAL_LOG = {'path': 'RUN_LOG.txt', 'bytes': '2281', 'sha256': '3033039946bfeb99f9b72d8098aca67523ba3a80b17d1b4869f16c3c24b1606b'}

TABLE_SCHEMAS = {
    "evidence/candidate_correlations.csv": (
        {"candidate_a", "candidate_b", "correlation"},
        {"candidate_a", "candidate_b"},
    ),
    "evidence/exploration_mouse_effects.csv": (
        {
            "mouse_id", "moved_raw_mean", "stationary_raw_mean", "raw_difference",
            "moved_nuisance_adjusted_mean", "stationary_nuisance_adjusted_mean",
            "nuisance_adjusted_difference",
        },
        set(),
    ),
    "evidence/fold_scores.csv": (
        {
            "held_out_mouse", "model", "ridge_alpha", "rho", "n_train", "n_test",
            "log_likelihood", "mean_log_likelihood", "innovation_rmse", "level_rmse",
            "level_r2",
        },
        {"model"},
    ),
    "evidence/model_scores.csv": (
        {
            "model", "mean_delta_log_score", "median_mouse_delta", "bootstrap_ci_low",
            "bootstrap_ci_high", "bayesian_bootstrap_probability_positive",
            "exact_sign_flip_p_two_sided", "exact_sign_flip_p_greater", "mice_improved",
            "mouse_count",
        },
        {"model"},
    ),
    "evidence/nested_model_scores.csv": (
        {
            "model", "reference", "mean_delta_log_score", "median_mouse_delta",
            "bootstrap_ci_low", "bootstrap_ci_high",
            "bayesian_bootstrap_probability_positive", "exact_sign_flip_p_two_sided",
            "exact_sign_flip_p_greater", "mice_improved", "mouse_count",
        },
        {"model", "reference"},
    ),
    "robustness_evidence/leave_one_mouse_out.csv": (
        {"excluded_mouse", "mean", "median"}, set()
    ),
    "robustness_evidence/prior_sensitivity.csv": (
        {
            "prior_mean_sd", "posterior_mean", "posterior_median", "ci95_low",
            "ci95_high", "probability_mean_gt_zero", "probability_mean_gt_0_1",
        },
        set(),
    ),
    "robustness_evidence/prospective_power.csv": (
        {"sessions_per_mouse", "mice", "standardized_effect", "power"}, set()
    ),
    "robustness_evidence/robust_estimators.csv": (
        {"estimator", "estimate", "exact_sign_flip_p"}, {"estimator"}
    ),
    "robustness_evidence/sample_size_t.csv": (
        {
            "scenario", "standardized_effect", "mice_for_80pct_power",
            "mice_for_90pct_power",
        },
        {"scenario"},
    ),
    "robustness_evidence/specification_curve.csv": (
        {
            "outcome", "session_subset", "estimator", "mouse_count", "estimate",
            "positive_mice", "exact_sign_flip_p",
        },
        {"outcome", "session_subset", "estimator"},
    ),
    "robustness_evidence/timing_specificity.csv": (
        {
            "candidate", "mean_true_minus_shift", "median_true_minus_shift",
            "mice_positive", "exact_sign_flip_p",
        },
        {"candidate"},
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_table(path: Path, required: set[str], text_columns: set[str]) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or ()) != required:
            raise RuntimeError(f"required fields drift: {path}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"empty evidence table: {path}")
    for row_index, row in enumerate(rows, start=2):
        for column in required:
            value = row[column]
            if value is None or not value.strip():
                raise RuntimeError(f"blank {column} at {path}:{row_index}")
            if column in text_columns:
                continue
            numeric = float(value)
            if not math.isfinite(numeric):
                raise RuntimeError(f"nonfinite {column} at {path}:{row_index}")
            is_probability = (
                column == "power"
                or "probability" in column
                or column.endswith("_p")
                or "_p_" in column
            )
            if is_probability and not 0.0 <= numeric <= 1.0:
                raise RuntimeError(f"out-of-range {column} at {path}:{row_index}")


def audit_json_numbers(value: object, label: str) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            audit_json_numbers(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            audit_json_numbers(child, f"{label}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"nonfinite JSON number: {label}")


def verify_cross_freeze_provenance(
    *,
    base_summary: dict[str, object],
    base_manifest: dict[str, object],
    robustness_manifest: dict[str, object],
    base_summary_sha256: str,
) -> str:
    """Bind the robustness freeze to the canonical base lock and summary."""

    dataset_lock_sha256 = verify_dataset_lock_provenance(
        base_summary, base_manifest
    )
    base_source = base_manifest.get("source")
    if not isinstance(base_source, dict):
        raise TypeError("base manifest source is missing or malformed")
    base_archive_sha256 = require_sha256(
        base_source.get("archive_sha256"),
        label="base manifest archive_sha256",
    )
    robustness_archive_sha256 = require_sha256(
        robustness_manifest.get("source_archive_sha256"),
        label="robustness manifest source_archive_sha256",
    )
    if base_archive_sha256 != robustness_archive_sha256:
        raise RuntimeError(
            "source archive SHA-256 differs between base and robustness manifests"
        )
    canonical_summary_sha256 = require_sha256(
        base_summary_sha256, label="base evidence summary SHA-256"
    )
    external_input = robustness_manifest.get("external_input")
    if not isinstance(external_input, dict):
        raise TypeError("robustness external_input is missing or malformed")
    summary_record = external_input.get("summary.json")
    if not isinstance(summary_record, dict):
        raise TypeError("robustness summary.json input record is missing")
    recorded_summary_sha256 = require_sha256(
        summary_record.get("sha256"),
        label="robustness summary.json input SHA-256",
    )
    if recorded_summary_sha256 != canonical_summary_sha256:
        raise RuntimeError(
            "base summary SHA-256 differs from robustness input record"
        )
    return dataset_lock_sha256


def main() -> int:
    evidence = Path(__file__).resolve().parent / "robustness_evidence"
    with (evidence / "SHA256SUMS.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    listed = {row["path"] for row in rows}
    if listed != EXPECTED_FILES or len(rows) != len(EXPECTED_FILES):
        raise RuntimeError("robustness evidence inventory drift")
    actual = {path.name for path in evidence.iterdir() if path.is_file()}
    if actual != (EXPECTED_FILES - {"RUN_LOG.txt"}) | {"SHA256SUMS.csv"}:
        raise RuntimeError(f"unexpected robustness evidence files: {sorted(actual)}")
    for row in rows:
        if row["path"] == "RUN_LOG.txt":
            if row != OMITTED_LOCAL_LOG:
                raise RuntimeError("omitted log checksum record drift")
            continue
        path = evidence / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            raise RuntimeError(f"size mismatch: {path.name}")
        require_sha256(row["sha256"], label=f"robustness checksum for {path.name}")
        if sha256(path) != row["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch: {path.name}")
    manifest = json.loads(
        (evidence / "FREEZE_MANIFEST.json").read_text(encoding="utf-8")
    )
    summary = json.loads((evidence / "summary.json").read_text(encoding="utf-8"))
    input_rows = list(
        csv.DictReader(
            (evidence / "INPUT_SHA256SUMS.csv").open(
                newline="", encoding="utf-8"
            )
        )
    )
    external_input = manifest["external_input"]
    if {row["path"] for row in input_rows} != set(external_input):
        raise RuntimeError("external input inventory drift")
    for row in input_rows:
        expected = external_input[row["path"]]
        require_sha256(
            row["sha256"], label=f"input checksum record for {row['path']}"
        )
        expected_sha256 = require_sha256(
            expected["sha256"], label=f"manifest input checksum for {row['path']}"
        )
        if int(row["bytes"]) != expected["bytes"]:
            raise RuntimeError(f"input size record drift: {row['path']}")
        if row["sha256"] != expected_sha256:
            raise RuntimeError(f"input SHA-256 record drift: {row['path']}")
    root = Path(__file__).resolve().parent
    base_summary_path = root / "evidence" / "summary.json"
    base_summary = json.loads(base_summary_path.read_text(encoding="utf-8"))
    base_manifest = json.loads(
        (root / "evidence" / "FREEZE_MANIFEST.json").read_text(encoding="utf-8")
    )
    lock_hash = verify_cross_freeze_provenance(
        base_summary=base_summary,
        base_manifest=base_manifest,
        robustness_manifest=manifest,
        base_summary_sha256=sha256(base_summary_path),
    )
    if sha256(root / "dataset_lock.json") != lock_hash:
        raise RuntimeError("dataset lock file differs from frozen provenance")
    if summary["mouse_count"] != manifest["cohort"]["mice"]:
        raise RuntimeError("mouse count differs between summary and manifest")
    if not summary["all_leave_one_mouse_out_means_positive"]:
        raise RuntimeError("leave-one-mouse-out direction gate differs from manifest")
    with (evidence / "prospective_power.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        power_rows = list(csv.DictReader(handle))
    by_sessions: dict[int, list[tuple[int, float]]] = {}
    for row in power_rows:
        if not row["power"]:
            raise RuntimeError("prospective power contains a blank value")
        power = float(row["power"])
        if not math.isfinite(power) or not 0.0 <= power <= 1.0:
            raise RuntimeError("prospective power contains a nonfinite/out-of-range value")
        by_sessions.setdefault(int(row["sessions_per_mouse"]), []).append(
            (int(row["mice"]), power)
        )
    for values in by_sessions.values():
        ordered = [power for _, power in sorted(values)]
        if any(right + 1e-10 < left for left, right in pairwise(ordered)):
            raise RuntimeError("prospective power is not monotone in mouse count")
    for relative, (required, text_columns) in TABLE_SCHEMAS.items():
        audit_table(root / relative, required, text_columns)
    audit_json_numbers(
        json.loads((root / "evidence" / "summary.json").read_text(encoding="utf-8")),
        "base_summary",
    )
    audit_json_numbers(summary, "robustness_summary")
    audit_json_numbers(manifest, "robustness_manifest")
    print(f"verified {len(rows) - 1} compact Moghadam robustness files (local log excluded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
