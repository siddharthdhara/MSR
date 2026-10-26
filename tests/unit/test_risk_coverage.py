from scripts.evaluate_risk_coverage import FOLD_OF


def test_fold_assignment_is_independent_of_size_cycle():
    assert FOLD_OF(0) == 0
    assert FOLD_OF(5) == 1
    assert FOLD_OF(25) == 0
