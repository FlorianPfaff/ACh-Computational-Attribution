"""Frozen feature and model definitions for the Moghadam external validation."""

BASE_FEATURES = (
    "log_speed",
    "abs_acceleration",
    "walking",
    "rearing",
    "grooming",
    "object_exploration",
    "task_test",
    "time_linear",
    "time_quadratic",
    "time_cubic",
)
RIDGE_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
MODEL_FEATURES: dict[str, tuple[str, ...]] = {
    "nuisance": BASE_FEATURES,
    "binary_novelty": BASE_FEATURES + tuple(f"moved_lag_{lag}" for lag in range(4)),
    "binary_shift_30s": BASE_FEATURES
    + tuple(f"moved_shift_lag_{lag}" for lag in range(4)),
    "surprise": BASE_FEATURES + tuple(f"surprise_lag_{lag}" for lag in range(4)),
    "surprise_shift_30s": BASE_FEATURES
    + tuple(f"surprise_shift_lag_{lag}" for lag in range(4)),
    "update": BASE_FEATURES + tuple(f"update_lag_{lag}" for lag in range(4)),
    "update_shift_30s": BASE_FEATURES
    + tuple(f"update_shift_lag_{lag}" for lag in range(4)),
    "recency": BASE_FEATURES + ("environment_recency",),
    "binary_recency": BASE_FEATURES
    + tuple(f"moved_lag_{lag}" for lag in range(4))
    + ("environment_recency",),
    "surprise_recency": BASE_FEATURES
    + tuple(f"surprise_lag_{lag}" for lag in range(4))
    + ("environment_recency",),
    "update_recency": BASE_FEATURES
    + tuple(f"update_lag_{lag}" for lag in range(4))
    + ("environment_recency",),
}
CANDIDATE_COLUMNS = ("moved", "surprise", "update", "environment_recency")

NESTED_COMPARISONS = (
    ("recency", "nuisance"),
    ("binary_recency", "recency"),
    ("surprise_recency", "recency"),
    ("update_recency", "recency"),
    ("update_recency", "surprise_recency"),
)
