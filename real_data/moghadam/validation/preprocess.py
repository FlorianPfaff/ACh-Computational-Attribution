"""Locked-session loading and prespecified candidate construction."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import MODEL_FEATURES


def canonical_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "time": "time",
        "dfof": "dfof",
        "speed": "speed",
        "exp_non_statobj": "moved",
        "exp_statobj": "stationary",
        "walking": "walking",
        "rearings": "rearing",
        "rearing": "rearing",
        "grooming": "grooming",
    }
    renamed: dict[str, str] = {}
    for column in frame.columns:
        key = re.sub(r"\s+", "_", str(column).strip().lower())
        if key in aliases:
            renamed[str(column)] = aliases[key]
    result = frame.rename(columns=renamed)
    required = set(aliases.values())
    missing = required.difference(result.columns)
    if missing:
        raise ValueError(f"missing required columns after canonicalization: {sorted(missing)}")
    return result[list(sorted(required))].copy()


def merge_short_gaps(mask: np.ndarray, time: np.ndarray, max_gap_seconds: float) -> np.ndarray:
    merged = mask.astype(bool).copy()
    false_indices = np.flatnonzero(~merged)
    if false_indices.size == 0:
        return merged
    start = 0
    while start < false_indices.size:
        end = start
        while end + 1 < false_indices.size and false_indices[end + 1] == false_indices[end] + 1:
            end += 1
        left = false_indices[start] - 1
        right = false_indices[end] + 1
        if left >= 0 and right < merged.size and merged[left] and merged[right]:
            if float(time[right] - time[left]) <= max_gap_seconds:
                merged[false_indices[start] : false_indices[end] + 1] = True
        start = end + 1
    return merged


def detect_bouts(
    time: np.ndarray,
    signal: np.ndarray,
    *,
    threshold: float = 0.5,
    minimum_duration: float = 0.4,
    merge_gap: float = 0.5,
) -> list[tuple[int, int]]:
    active = merge_short_gaps(signal > threshold, time, merge_gap)
    changes = np.diff(np.concatenate(([False], active, [False])).astype(int))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    bouts: list[tuple[int, int]] = []
    for start, stop in zip(starts, stops, strict=True):
        duration = float(time[max(start, stop - 1)] - time[start])
        if duration >= minimum_duration:
            bouts.append((int(start), int(stop)))
    return bouts


def add_lags(frame: pd.DataFrame, source: str, prefix: str, max_lag: int = 3) -> None:
    for lag in range(max_lag + 1):
        frame[f"{prefix}_lag_{lag}"] = frame[source].shift(lag, fill_value=0.0)


def load_session(data_root: Path, metadata: dict[str, Any], max_seconds: int) -> pd.DataFrame:
    path = data_root / str(metadata["csv"])
    raw = canonical_columns(pd.read_csv(path, low_memory=False))
    for column in raw.columns:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    raw = raw.dropna(subset=["time", "dfof"]).copy()
    raw["speed"] = raw["speed"].fillna(0.0).clip(lower=0.0)
    for column in ("moved", "stationary", "walking", "rearing", "grooming"):
        raw[column] = raw[column].fillna(0.0).clip(lower=0.0, upper=1.0)

    time = raw["time"].to_numpy(dtype=float)
    if np.any(np.diff(time) < 0.0) or not np.all(np.isfinite(time)):
        time = np.arange(len(raw), dtype=float) / 30.0
        raw["time"] = time
    onset = float(metadata["onset_seconds"])
    relative = time - onset
    mask = (relative >= 0.0) & (relative < float(max_seconds))
    raw = raw.loc[mask].copy()
    relative = relative[mask]
    if len(raw) < 100:
        raise ValueError(f"too little post-onset data in {metadata['csv']}")
    raw["relative_time"] = relative

    is_test = int(metadata["task"]) == 1
    moved_profile = raw["moved"].to_numpy(dtype=float) if is_test else np.zeros(len(raw))
    surprise_profile = np.zeros(len(raw), dtype=float)
    update_profile = np.zeros(len(raw), dtype=float)
    if is_test:
        bouts = detect_bouts(
            raw["relative_time"].to_numpy(dtype=float),
            raw["moved"].to_numpy(dtype=float),
        )
        alpha_changed = 1.0
        alpha_familiar = 9.0
        for start, stop in bouts:
            probability = alpha_changed / (alpha_changed + alpha_familiar)
            surprise = -math.log(max(probability, np.finfo(float).tiny))
            update = (1.0 - probability) / (alpha_changed + alpha_familiar + 1.0)
            surprise_profile[start:stop] = surprise
            update_profile[start:stop] = update
            alpha_changed += 1.0
    raw["moved_candidate"] = moved_profile
    raw["surprise_candidate"] = surprise_profile
    raw["update_candidate"] = update_profile
    raw["second"] = np.floor(raw["relative_time"]).astype(int)

    aggregated = raw.groupby("second", sort=True).agg(
        response=("dfof", "mean"),
        speed=("speed", "mean"),
        moved=("moved_candidate", "mean"),
        surprise=("surprise_candidate", "mean"),
        update=("update_candidate", "mean"),
        moved_observed=("moved", "mean"),
        stationary_observed=("stationary", "mean"),
        walking=("walking", "mean"),
        rearing=("rearing", "mean"),
        grooming=("grooming", "mean"),
    ).reset_index()
    response = aggregated["response"].to_numpy(dtype=float)
    response_std = float(np.std(response))
    if not np.isfinite(response_std) or response_std <= 1e-12:
        raise ValueError(f"response is constant in {metadata['csv']}")
    aggregated["response"] = (response - float(np.mean(response))) / response_std
    speed = aggregated["speed"].to_numpy(dtype=float)
    aggregated["log_speed"] = np.log2(np.maximum(speed, 0.0) + 0.01)
    aggregated["abs_acceleration"] = np.abs(np.diff(speed, prepend=speed[0]))
    aggregated["object_exploration"] = np.clip(
        aggregated["moved_observed"] + aggregated["stationary_observed"], 0.0, 1.0
    )
    task = int(metadata["task"])
    aggregated["task_test"] = float(task)
    scaled_time = aggregated["second"].to_numpy(dtype=float) / float(max_seconds)
    aggregated["time_linear"] = scaled_time
    aggregated["time_quadratic"] = scaled_time**2
    aggregated["time_cubic"] = scaled_time**3
    aggregated["environment_recency"] = np.exp(
        -aggregated["second"].to_numpy(dtype=float) / 23.0
    )

    session_id = f"M{metadata['mouse_id']}_T{metadata['trial_id']}_K{task}"
    aggregated["mouse_id"] = int(metadata["mouse_id"])
    aggregated["trial_id"] = int(metadata["trial_id"])
    aggregated["task"] = task
    aggregated["session_id"] = session_id
    aggregated["source_csv_sha256"] = str(metadata["csv_sha256"])
    for source in ("moved", "surprise", "update"):
        aggregated[f"{source}_shift"] = aggregated[source].shift(30, fill_value=0.0)
        add_lags(aggregated, source, source)
        add_lags(aggregated, f"{source}_shift", f"{source}_shift")
    return aggregated


def load_dataset(data_root: Path, lock: dict[str, Any], max_seconds: int) -> pd.DataFrame:
    sessions = [load_session(data_root, metadata, max_seconds) for metadata in lock["sessions"]]
    frame = pd.concat(sessions, ignore_index=True)
    frame = frame.sort_values(["mouse_id", "session_id", "second"]).reset_index(drop=True)
    for name, features in MODEL_FEATURES.items():
        missing = set(features).difference(frame.columns)
        if missing:
            raise RuntimeError(f"model {name} references missing features: {sorted(missing)}")
    return frame
