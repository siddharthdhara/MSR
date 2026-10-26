"""Risk-constrained selective routing from paired potential outcomes."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt

from ads.calibrated_policy import ACTIONS, DEFAULT_ACTION_COSTS


@dataclass(frozen=True)
class RiskPolicyResult:
    action_by_size: dict[int, str]
    paired_uplift: dict[int, dict[str, float]]


class RiskConstrainedPolicy:
    """Choose an intervention only when paired uplift clears a safety margin.

    Calibration rows must contain all candidate actions for each scene. The
    paired comparison removes scene difficulty from action selection.
    """

    def __init__(
        self,
        result: RiskPolicyResult,
        *,
        min_uplift: float = 0.02,
        cost_weight: float = 0.01,
    ):
        self.result = result
        self.min_uplift = min_uplift
        self.cost_weight = cost_weight

    @classmethod
    def fit(
        cls,
        rows: list[dict],
        *,
        min_uplift: float = 0.02,
        cost_weight: float = 0.01,
        safety_z: float = 0.0,
    ) -> "RiskConstrainedPolicy":
        grouped: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
        for row in rows:
            if row.get("condition") in ACTIONS:
                grouped[(int(row["scene"]), int(row["decoy_size_px"]))][
                    row["condition"]
                ] = int(row.get("outcome") == "CORRECT")
        by_size: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for (_, size), values in grouped.items():
            if "NONE" not in values:
                continue
            for action in ACTIONS:
                if action in values:
                    by_size[size][action].append(values[action] - values["NONE"])

        selected: dict[int, str] = {}
        uplift: dict[int, dict[str, float]] = {}
        for size, actions in by_size.items():
            uplift[size] = {}
            best = "NONE"
            best_score = 0.0
            for action, deltas in actions.items():
                if action == "NONE":
                    uplift[size][action] = 0.0
                    continue
                mean = sum(deltas) / len(deltas)
                se = sqrt(max(mean * (1 - mean), 0.0) / len(deltas))
                safe_uplift = mean - safety_z * se
                uplift[size][action] = round(mean, 6)
                score = safe_uplift - cost_weight * DEFAULT_ACTION_COSTS[action]
                if safe_uplift >= min_uplift and score > best_score:
                    best, best_score = action, score
            selected[size] = best
        return cls(
            RiskPolicyResult(action_by_size=selected, paired_uplift=uplift),
            min_uplift=min_uplift,
            cost_weight=cost_weight,
        )

    def choose(self, size: int) -> str:
        return self.result.action_by_size.get(int(size), "NONE")
