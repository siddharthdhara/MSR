from scripts.evaluate_risk_transfer import target_bin


def test_real_image_target_is_mapped_to_nearest_training_bin():
    assert target_bin({"target_min_side_px": 64, "image_long_side": 512}) == 32
