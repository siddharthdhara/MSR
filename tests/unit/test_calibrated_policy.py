from ads.calibrated_policy import CalibratedPolicy


def test_policy_fits_action_per_target_size():
    rows = [
        {"decoy_size_px": 16, "condition": "NONE", "outcome": "OTHER"},
        {"decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"},
        {"decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"},
        {"decoy_size_px": 16, "condition": "TEXT_COORD", "outcome": "CORRECT"},
    ]
    assert CalibratedPolicy.fit(rows, min_train_gain=0).choose(16) == "BOX6"


def test_policy_ignores_unseen_size_conservatively():
    policy = CalibratedPolicy.fit(
        [{"decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"}]
    )
    assert policy.choose(32) == "NONE"


def test_policy_can_interpolate_to_nearest_calibrated_size():
    policy = CalibratedPolicy.fit(
        [
            {"decoy_size_px": 16, "condition": "NONE", "outcome": "OTHER"},
            {"decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"},
        ],
        min_train_gain=0,
    )
    assert policy.choose(32) == "NONE"
    assert policy.choose_nearest(32) == "BOX6"


def test_policy_ignores_failed_rows():
    policy = CalibratedPolicy.fit(
        [{"decoy_size_px": 16, "condition": "BOX6", "outcome": "OTHER"}]
    )
    assert policy.choose(16) == "NONE"


def test_lcb_selection_is_conservative():
    rows = []
    for action in ("NONE", "ARROW"):
        for i in range(10):
            correct = action == "ARROW" and i < 6
            correct = correct or (action == "NONE" and i < 5)
            rows.append(
                {
                    "decoy_size_px": 16,
                    "condition": action,
                    "outcome": "CORRECT" if correct else "OTHER",
                }
            )
    policy = CalibratedPolicy.fit(rows, selection="lcb", min_train_gain=0.0)
    assert policy.choose(16) == "NONE"


def test_constraint_filters_before_utility_maximization():
    rows = [
        {"decoy_size_px": 16, "condition": "NONE", "outcome": "CORRECT"},
        {"decoy_size_px": 16, "condition": "BOX6", "outcome": "CORRECT"},
        {"decoy_size_px": 16, "condition": "ARROW", "outcome": "CORRECT"},
        {"decoy_size_px": 16, "condition": "ARROW", "outcome": "CORRECT"},
    ]
    policy = CalibratedPolicy.fit(
        rows,
        min_train_gain=0.5,
        cost_weight=0.0,
    )
    assert policy.choose(16) == "NONE"


def test_feasible_lower_utility_action_is_not_discarded():
    rows = []
    for action, correct_count in (("NONE", 5), ("BOX6", 8), ("ARROW", 6)):
        rows.extend(
            {
                "decoy_size_px": 16,
                "condition": action,
                "outcome": "CORRECT" if i < correct_count else "OTHER",
            }
            for i in range(10)
        )
    policy = CalibratedPolicy.fit(
        rows,
        min_train_gain=0.11,
        cost_weight=0.3,
        action_costs={"NONE": 0.0, "BOX6": 1.0, "ARROW": 0.0},
    )
    assert policy.choose(16) == "BOX6"
