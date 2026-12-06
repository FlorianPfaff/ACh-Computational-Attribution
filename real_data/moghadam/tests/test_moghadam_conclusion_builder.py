from __future__ import annotations

from real_data.moghadam.validation.run import build_external_validation_conclusion


def _row(
    *,
    mean: float,
    improved: int,
    low: float,
    high: float,
    p_value: float,
) -> dict[str, float | int]:
    return {
        "mean_delta_log_score": mean,
        "mice_improved": improved,
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "exact_sign_flip_p_two_sided": p_value,
    }


def test_external_validation_conclusion_is_computed_from_results() -> None:
    negative_exploration = {
        "mean_nuisance_adjusted_difference": -0.1,
        "mice_positive": 1,
        "bootstrap_ci_low": -0.2,
        "exact_sign_flip_p_two_sided": 1.0,
    }
    negative = build_external_validation_conclusion(
        negative_exploration,
        _row(mean=-0.1, improved=1, low=-0.2, high=0.1, p_value=1.0),
        _row(mean=0.0, improved=0, low=-0.2, high=0.1, p_value=1.0),
        _row(mean=0.0, improved=0, low=-0.2, high=0.1, p_value=1.0),
        _row(mean=0.0, improved=0, low=-0.2, high=0.1, p_value=1.0),
    )
    assert negative["moved_object_direction_reproduced"] is False
    assert negative["recency_model_direction_positive"] is False
    assert negative["update_adds_beyond_recency"] is False
    assert negative["surprise_adds_beyond_recency"] is False
    assert negative["update_distinguished_from_surprise"] is False
    assert "not reproduced" in negative["statement"]
    assert "no positive mean" in negative["statement"]

    positive_exploration = {
        "mean_nuisance_adjusted_difference": 0.1,
        "mice_positive": 6,
        "bootstrap_ci_low": 0.01,
        "exact_sign_flip_p_two_sided": 0.03125,
    }
    positive = build_external_validation_conclusion(
        positive_exploration,
        _row(mean=0.1, improved=6, low=0.01, high=0.2, p_value=0.03125),
        _row(mean=0.1, improved=6, low=0.01, high=0.2, p_value=0.03125),
        _row(mean=0.1, improved=6, low=0.01, high=0.2, p_value=0.03125),
        _row(mean=0.1, improved=6, low=0.01, high=0.2, p_value=0.03125),
    )
    assert positive["moved_object_direction_reproduced"] is True
    assert positive["recency_model_direction_positive"] is True
    assert positive["update_adds_beyond_recency"] is True
    assert positive["surprise_adds_beyond_recency"] is True
    assert positive["update_distinguished_from_surprise"] is True
    assert "is reproduced" in positive["statement"]
    assert "positive held-out advantage" in positive["statement"]
    assert positive["statement"] != negative["statement"]
