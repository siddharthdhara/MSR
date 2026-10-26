import pytest

from ads.counterfactual_router import CounterfactualRouter, Evidence, marker_risk


def test_small_nearby_target_routes_to_text_coordinate():
    decision = CounterfactualRouter().initial_route(
        target_cells=0.5,
        marker_distance_cells=0.2,
    )
    assert decision.action == "TEXT_COORD"
    assert decision.additional_call


def test_large_distant_target_routes_to_box():
    decision = CounterfactualRouter().initial_route(
        target_cells=4.0,
        marker_distance_cells=3.0,
    )
    assert decision.action == "BOX6"
    assert decision.risk < 0.35


def test_calibrated_intervention_overrides_safe_default():
    decision = CounterfactualRouter(preferred_action="ARROW").initial_route(
        target_cells=4.0,
        marker_distance_cells=3.0,
    )
    assert decision.action == "ARROW"


def test_agreement_accepts_counterfactual():
    router = CounterfactualRouter()
    result = router.finalize(
        Evidence("yellow", 0.7, "NONE", 1.5),
        Evidence("yellow", 0.6, "TEXT_COORD", 1.5),
    )
    assert result.answer == "yellow"
    assert "agree" in result.reason


def test_disagreement_requires_confidence_advantage():
    router = CounterfactualRouter(disagreement_margin=0.1)
    result = router.finalize(
        Evidence("red", 0.8, "NONE", 1.5),
        Evidence("yellow", 0.85, "TEXT_COORD", 1.5),
    )
    assert result.answer == "red"
    assert result.action == "NONE"


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        marker_risk(-1, None)


def test_none_is_not_a_counterfactual_preference():
    with pytest.raises(ValueError):
        CounterfactualRouter(preferred_action="NONE")


def test_probe_is_gated_by_confidence_or_marker_risk():
    router = CounterfactualRouter(confidence_threshold=0.8, risk_threshold=0.35)
    assert not router.should_probe(Evidence("yellow", 0.9, "NONE", 4.0, 3.0))
    assert router.should_probe(Evidence("yellow", 0.7, "NONE", 4.0, 3.0))
    assert router.should_probe(Evidence("yellow", 0.9, "NONE", 0.5, 0.2))
