import pytest

from ads.marker_safe_policy import choose_marker_plan, text_hint_for_bbox


def test_small_target_routes_to_text_hint():
    plan = choose_marker_plan((100, 100, 140, 140), image_long_side_px=512)
    assert plan.mode == "TEXT_HINT"
    assert "fewer" in plan.reason


def test_large_target_with_safe_gap_uses_box():
    plan = choose_marker_plan(
        (100, 100, 220, 220),
        image_long_side_px=512,
        requested_gap_px=32,
    )
    assert plan.mode == "BOX"
    assert plan.gap_px == 32


def test_invalid_geometry_is_rejected():
    with pytest.raises(ValueError):
        choose_marker_plan((0, 0, 10, 10), image_long_side_px=0)


def test_text_hint_uses_bbox_center():
    assert text_hint_for_bbox("What color?", (10, 20, 30, 40)) == (
        "What color? The target is near pixel (20, 30)."
    )
