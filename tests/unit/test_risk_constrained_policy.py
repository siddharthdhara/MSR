from ads.risk_constrained_policy import RiskConstrainedPolicy


def test_paired_uplift_policy_abstains_without_reliable_gain():
    rows = []
    for scene in range(10):
        rows.extend(
            [
                {"scene": scene, "decoy_size_px": 16, "condition": "NONE", "outcome": "CORRECT" if scene >= 6 else "OTHER"},
                {"scene": scene, "decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"},
            ]
        )
    policy = RiskConstrainedPolicy.fit(rows, min_uplift=0.02)
    assert policy.choose(16) == "BOX6"


def test_unseen_size_abstains():
    policy = RiskConstrainedPolicy.fit([])
    assert policy.choose(80) == "NONE"
