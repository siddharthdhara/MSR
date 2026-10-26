from scripts.evaluate_router_frontier import evaluate


def test_frontier_evaluation_reports_cost_and_interventions():
    by_scene = {
        1: {
            "NONE": {"outcome": "CORRECT", "decoy_size_px": 16},
            "BOX6": {"outcome": "OTHER", "decoy_size_px": 16},
        }
    }

    class Policy:
        def choose(self, size):
            return "NONE"

    result = evaluate(by_scene, Policy(), [1])
    assert result["accuracy"] == 100.0
    assert result["mean_cost"] == 0.0
    assert result["intervention_rate"] == 0.0
