"""Leakage-controlled action calibration for marker routing."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import sqrt
from typing import Iterable

ACTIONS = ("NONE", "BOX6", "PAD16", "PAD32", "ARROW", "TEXT_COORD", "DUAL_VIEW")
DEFAULT_ACTION_COSTS = {
    "NONE": 0.0,
    "BOX6": 1.0,
    "PAD16": 1.0,
    "PAD32": 1.0,
    "ARROW": 1.0,
    "TEXT_COORD": 0.5,
    "DUAL_VIEW": 2.0,
}


@dataclass(frozen=True)
class CalibrationResult:
    action_by_size: dict[tuple[int, bool], str]
    train_counts: dict[tuple[int, bool], dict[str, int]]


class CalibratedPolicy:
    """Choose a conservative action per model and target-size bin.

    Texture is intentionally not used for routing: the held-out comparison
    showed that splitting sparse calibration data by texture reduced transfer
    robustness.
    """

    def __init__(
        self,
        calibration: CalibrationResult,
        min_train_gain: float = 0.02,
        action_costs: dict[str, float] | None = None,
    ):
        self._calibration = calibration
        self._min_train_gain = min_train_gain
        self._action_costs = dict(action_costs or DEFAULT_ACTION_COSTS)

    @classmethod
    def fit(
        cls,
        rows: Iterable[dict],
        min_train_gain: float = 0.02,
        cost_weight: float = 0.0,
        selection: str = "point",
        confidence_z: float = 1.96,
        action_costs: dict[str, float] | None = None,
    ) -> "CalibratedPolicy":
        if selection not in {"point", "lcb"}:
            raise ValueError("selection must be 'point' or 'lcb'")
        if confidence_z < 0:
            raise ValueError("confidence_z must be non-negative")
        successes: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        totals: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for row in rows:
            action = row.get("condition")
            if action not in ACTIONS:
                continue
            size = int(row["decoy_size_px"])
            totals[size][action] += 1
            successes[size][action] += int(row.get("outcome") == "CORRECT")
        costs = action_costs or DEFAULT_ACTION_COSTS

        def score(size: int, action: str, upper: bool = False) -> float:
            n = totals[size].get(action, 0)
            if not n:
                return float("-inf")
            p = successes[size][action] / n
            uncertainty = confidence_z * sqrt(max(p * (1 - p), 0.0) / n)
            if selection == "point":
                return p
            return p + uncertainty if upper else p - uncertainty

        selected = {}
        for key in totals:
            if totals[key].get("NONE", 0) == 0:
                continue
            # For LCB selection, require the action lower bound to clear the
            # baseline upper bound; this keeps the abstention decision
            # conservative under uncertainty.
            none_score = score(key, "NONE", upper=selection == "lcb")
            feasible = [
                action
                for action in ACTIONS
                if action != "NONE"
                and score(key, action, upper=False)
                >= none_score + min_train_gain
            ]
            selected[key] = (
                max(
                    feasible,
                    key=lambda action: (
                        score(key, action, upper=selection == "lcb")
                        - cost_weight * costs.get(action, 0.0),
                        -ACTIONS.index(action),
                    ),
                )
                if feasible
                else "NONE"
            )
        return cls(
            CalibrationResult(
                action_by_size=selected,
                train_counts={size: dict(values) for size, values in totals.items()},
            ),
            min_train_gain=min_train_gain,
            action_costs=costs,
        )

    def choose(self, decoy_size_px: int, textured: bool = False) -> str:
        """Return the calibrated action, conservatively falling back to NONE."""
        return self._calibration.action_by_size.get(int(decoy_size_px), "NONE")

    def choose_nearest(self, decoy_size_px: int) -> str:
        """Use the closest calibrated size bin when an exact bin is unseen."""
        size = int(decoy_size_px)
        if size in self._calibration.action_by_size:
            return self._calibration.action_by_size[size]
        if not self._calibration.action_by_size:
            return "NONE"
        nearest = min(
            self._calibration.action_by_size,
            key=lambda candidate: (abs(candidate - size), candidate),
        )
        return self._calibration.action_by_size[nearest]

    @property
    def result(self) -> CalibrationResult:
        return self._calibration
