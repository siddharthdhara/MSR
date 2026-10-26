from scripts.evaluate_router_baselines import correct


def test_baseline_correctness_uses_published_outcome():
    assert correct({"outcome": "CORRECT"}) == 1
    assert correct({"outcome": "STALE"}) == 0
