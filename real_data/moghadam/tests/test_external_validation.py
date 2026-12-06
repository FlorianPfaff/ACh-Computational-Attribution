from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from real_data.moghadam.validation import modeling, preprocess, provenance
from real_data.moghadam.validation.constants import MODEL_FEATURES


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(root: Path) -> tuple[Path, Path]:
    archive = root / "all_data.zip"
    archive.write_bytes(b"synthetic archive lock")
    sessions = []
    rng = np.random.default_rng(4)
    for mouse in range(1, 4):
        for task in (0, 1):
            directory = root / "extracted" / f"M{mouse}_K{task}"
            directory.mkdir(parents=True)
            time = np.arange(600, dtype=float) / 10.0
            speed = np.maximum(0.0, 4.0 + np.sin(time / 5.0) + rng.normal(0.0, 0.2, len(time)))
            moved = np.zeros(len(time))
            stationary = np.zeros(len(time))
            for start in (10, 25, 42):
                target = moved if task else stationary
                target[(time >= start) & (time < start + 2.0)] = 1.0
            response = 0.08 * np.log2(speed + 0.01) + 0.5 * moved + 0.35 * np.exp(-time / 23.0)
            response += rng.normal(0.0, 0.15, len(time))
            frame = pd.DataFrame(
                {
                    "time": time,
                    "dfof": response,
                    "speed": speed,
                    "exp_non_statobj": moved,
                    "exp_statobj": stationary,
                    "walking": (speed > 4.0).astype(float),
                    "rearings": np.zeros(len(time)),
                    "grooming": np.zeros(len(time)),
                }
            )
            csv_path = directory / f"M{mouse}_K{task}_data.csv"
            frame.to_csv(csv_path, index=False)
            sessions.append(
                {
                    "csv": csv_path.relative_to(root).as_posix(),
                    "csv_sha256": sha(csv_path),
                    "mouse_id": mouse,
                    "trial_id": 1,
                    "task": task,
                    "onset_seconds": 0.0,
                }
            )
    lock = {
        "archive": {
            "path": "all_data.zip",
            "size_bytes": archive.stat().st_size,
            "sha256": sha(archive),
        },
        "sessions": sessions,
    }
    lock_path = root / "lock.json"
    lock_path.write_text(json.dumps(lock))
    return root, lock_path


def test_detect_bouts_merges_short_gaps() -> None:
    time = np.arange(100, dtype=float) / 10.0
    signal = np.zeros(100)
    signal[10:20] = 1.0
    signal[22:30] = 1.0
    assert preprocess.detect_bouts(time, signal, merge_gap=0.5) == [(10, 30)]


def test_dataset_lock_and_held_out_models(tmp_path: Path) -> None:
    data_root, lock_path = make_fixture(tmp_path)
    lock = json.loads(lock_path.read_text())
    provenance.verify_dataset(data_root, lock)
    data = preprocess.load_dataset(data_root, lock, max_seconds=60)
    train = data[data.mouse_id != 3]
    test = data[data.mouse_id == 3]
    nuisance = modeling.fit_given_alpha(train, MODEL_FEATURES["nuisance"], 1.0)
    combined = modeling.fit_given_alpha(train, MODEL_FEATURES["binary_recency"], 1.0)
    assert float(modeling.score_model(combined, test)["mean_log_likelihood"]) > float(
        modeling.score_model(nuisance, test)["mean_log_likelihood"]
    )


def test_checksum_drift_is_rejected(tmp_path: Path) -> None:
    data_root, lock_path = make_fixture(tmp_path)
    lock = json.loads(lock_path.read_text())
    path = data_root / lock["sessions"][0]["csv"]
    path.write_text(path.read_text() + "\n")
    try:
        provenance.verify_dataset(data_root, lock)
    except RuntimeError as error:
        assert "checksum" in str(error)
    else:
        raise AssertionError("checksum drift was not rejected")


def test_post_onset_window_uses_relative_time(tmp_path: Path) -> None:
    directory = tmp_path / "extracted" / "M1_K0"
    directory.mkdir(parents=True)
    time = np.arange(700, dtype=float) / 10.0
    frame = pd.DataFrame(
        {
            "time": time,
            "dfof": np.sin(time / 7.0),
            "speed": np.ones(len(time)),
            "exp_non_statobj": np.zeros(len(time)),
            "exp_statobj": np.zeros(len(time)),
            "walking": np.zeros(len(time)),
            "rearings": np.zeros(len(time)),
            "grooming": np.zeros(len(time)),
        }
    )
    csv_path = directory / "M1_K0_data.csv"
    frame.to_csv(csv_path, index=False)
    metadata = {
        "csv": csv_path.relative_to(tmp_path).as_posix(),
        "csv_sha256": sha(csv_path),
        "mouse_id": 1,
        "trial_id": 1,
        "task": 0,
        "onset_seconds": 5.0,
    }
    loaded = preprocess.load_session(tmp_path, metadata, max_seconds=60)
    assert loaded["second"].min() == 0
    assert loaded["second"].max() == 59
    assert len(loaded) == 60


def test_pairwise_bootstrap_reports_incremental_model_score() -> None:
    folds = []
    for mouse, nuisance, recency in ((1, -1.0, -0.8), (2, -1.1, -1.0), (3, -0.9, -0.85)):
        for model, score in (("nuisance", nuisance), ("recency", recency)):
            folds.append(
                modeling.FoldScore(
                    held_out_mouse=mouse,
                    model=model,
                    ridge_alpha=1.0,
                    rho=0.0,
                    n_train=100,
                    n_test=20,
                    log_likelihood=score * 20,
                    mean_log_likelihood=score,
                    innovation_rmse=1.0,
                    level_rmse=1.0,
                    level_r2=0.0,
                )
            )
    row = modeling.bootstrap_pairwise_deltas(
        folds, (("recency", "nuisance"),), seed=1, draws=2_000
    )[0]
    assert row["mean_delta_log_score"] > 0.0
    assert row["mice_improved"] == 3
    assert row["bootstrap_ci_low"] > 0.0


def test_exact_sign_flip_and_bayesian_bootstrap_are_reported() -> None:
    deltas = np.array([0.3, 0.2, 0.1])
    two_sided, greater = modeling.exact_sign_flip_pvalues(deltas)
    assert two_sided == 0.25
    assert greater == 0.125
    summary = modeling.paired_group_summary(deltas, seed=2, draws=4_000)
    assert summary["exact_sign_flip_p_two_sided"] == two_sided
    assert summary["exact_sign_flip_p_greater"] == greater
    assert summary["bayesian_bootstrap_probability_positive"] > 0.99


def test_exact_sign_flip_rejects_excessive_group_count() -> None:
    with np.testing.assert_raises(ValueError):
        modeling.exact_sign_flip_pvalues(np.ones(21))
