"""Confidence-aware counterfactual routing for visual evidence.

The router first considers the unmarked image, then uses target geometry and
answer confidence to decide whether an alternate observation is warranted.
It prefers agreement between independent views and charges an explicit cost
for additional VLM calls or visual interventions.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Literal

RouteAction = Literal["NONE", "TEXT_COORD", "BOX6", "ARROW", "DUAL_VIEW"]


@dataclass(frozen=True)
class Evidence:
    answer: str
    confidence: float
    action: RouteAction
    target_cells: float
    marker_distance_cells: float | None = None


@dataclass(frozen=True)
class RoutingDecision:
    action: RouteAction
    answer: str | None
    risk: float
    reason: str
    additional_call: bool


DEFAULT_COSTS = {
    "NONE": 0.0,
    "TEXT_COORD": 0.5,
    "BOX6": 1.0,
    "DUAL_VIEW": 2.0,
}


def marker_risk(
    target_cells: float,
    marker_distance_cells: float | None,
) -> float:
    """Estimate marker interference risk from token geometry."""
    if target_cells < 0:
        raise ValueError("target_cells must be non-negative")
    if marker_distance_cells is not None and marker_distance_cells < 0:
        raise ValueError("marker_distance_cells must be non-negative")
    size_term = 1.0 / (1.0 + exp(3.0 * (target_cells - 2.0)))
    distance_term = (
        0.0
        if marker_distance_cells is None
        else 1.0 / (1.0 + exp(3.0 * (marker_distance_cells - 1.0)))
    )
    return min(1.0, 0.7 * size_term + 0.3 * distance_term)


class CounterfactualRouter:
    """Route between no marker and alternate evidence using held-out thresholds."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.8,
        risk_threshold: float = 0.35,
        disagreement_margin: float = 0.1,
        preferred_action: RouteAction | None = None,
        action_costs: dict[str, float] | None = None,
    ):
        if not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not 0 <= risk_threshold <= 1:
            raise ValueError("risk_threshold must be in [0, 1]")
        if not 0 <= disagreement_margin <= 1:
            raise ValueError("disagreement_margin must be in [0, 1]")
        if preferred_action == "NONE":
            raise ValueError("preferred_action must be an intervention")
        self.confidence_threshold = confidence_threshold
        self.risk_threshold = risk_threshold
        self.disagreement_margin = disagreement_margin
        self.preferred_action = preferred_action
        self.action_costs = dict(action_costs or DEFAULT_COSTS)

    def initial_route(
        self,
        *,
        target_cells: float,
        marker_distance_cells: float | None,
    ) -> RoutingDecision:
        risk = marker_risk(target_cells, marker_distance_cells)
        if risk >= self.risk_threshold:
            action: RouteAction = "TEXT_COORD"
        elif self.preferred_action is not None:
            action = self.preferred_action
        else:
            action = "BOX6"
        if action == "TEXT_COORD":
            return RoutingDecision(
                action="TEXT_COORD",
                answer=None,
                risk=risk,
                reason="high predicted marker interference risk",
                additional_call=True,
            )
        return RoutingDecision(
            action=action,
            answer=None,
            reason="calibrated intervention is preferred",
            risk=risk,
            additional_call=True,
        )

    def finalize(
        self,
        baseline: Evidence,
        alternate: Evidence | None,
    ) -> RoutingDecision:
        risk = marker_risk(baseline.target_cells, baseline.marker_distance_cells)
        if alternate is None:
            return RoutingDecision(
                action="NONE",
                answer=baseline.answer,
                risk=risk,
                reason="no counterfactual evidence available",
                additional_call=False,
            )
        if baseline.answer.strip().lower() == alternate.answer.strip().lower():
            return RoutingDecision(
                action=alternate.action,
                answer=alternate.answer,
                risk=risk,
                reason="baseline and counterfactual answers agree",
                additional_call=True,
            )
        if alternate.confidence >= baseline.confidence + self.disagreement_margin:
            return RoutingDecision(
                action=alternate.action,
                answer=alternate.answer,
                risk=risk,
                reason="counterfactual has a meaningful confidence advantage",
                additional_call=True,
            )
        return RoutingDecision(
            action="NONE",
            answer=baseline.answer,
            risk=risk,
            reason="disagreement without sufficient confidence advantage",
            additional_call=True,
        )

    def should_probe(self, baseline: Evidence) -> bool:
        """Return whether a counterfactual view is worth its extra model call."""
        risk = marker_risk(baseline.target_cells, baseline.marker_distance_cells)
        return (
            baseline.confidence < self.confidence_threshold
            or risk >= self.risk_threshold
        )
