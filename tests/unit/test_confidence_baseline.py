from scripts.evaluate_confidence_baseline import VARIANTS


def test_confidence_baseline_has_unmarked_control():
    assert VARIANTS[0] == "NONE"
