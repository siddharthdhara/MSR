"""Risk-aware marker placement for small visual referents.

The policy uses the measured token geometry of the target and the proposed
marker. It never draws a marker when the target is too small or too close to
the marker for the selected vision-token cell size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MarkerMode = Literal["BOX", "TEXT_HINT", "NONE"]


@dataclass(frozen=True)
class MarkerPlan:
    mode: MarkerMode
    gap_px: int | None
    target_cells: float
    marker_distance_cells: float | None
    reason: str


def _min_side(bbox: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, min(x2 - x1, y2 - y1))


def choose_marker_plan(
    target_bbox: tuple[float, float, float, float],
    *,
    image_long_side_px: float,
    token_cell_px_at_512: float = 28.0,
    requested_gap_px: int = 6,
    min_target_cells: float = 2.0,
    min_marker_distance_cells: float = 1.0,
) -> MarkerPlan:
    """Choose a marker mode from target geometry.

    Coordinates are in the original image. The token cell is scaled with the
    image's long side, matching the fixed-pixel analysis in the paper.
    """
    if image_long_side_px <= 0:
        raise ValueError("image_long_side_px must be positive")
    if token_cell_px_at_512 <= 0:
        raise ValueError("token_cell_px_at_512 must be positive")
    if requested_gap_px < 0:
        raise ValueError("requested_gap_px must be non-negative")
    if min_target_cells <= 0 or min_marker_distance_cells < 0:
        raise ValueError("cell thresholds must be non-negative, with target > 0")

    scale = image_long_side_px / 512.0
    cell_px = token_cell_px_at_512 * scale
    target_cells = _min_side(target_bbox) / cell_px
    distance_px = float(requested_gap_px)
    distance_cells = distance_px / cell_px

    if target_cells < min_target_cells:
        return MarkerPlan(
            mode="TEXT_HINT",
            gap_px=None,
            target_cells=target_cells,
            marker_distance_cells=distance_cells,
            reason="target spans fewer than the safe minimum token cells",
        )
    if distance_cells < min_marker_distance_cells:
        return MarkerPlan(
            mode="TEXT_HINT",
            gap_px=None,
            target_cells=target_cells,
            marker_distance_cells=distance_cells,
            reason="marker is inside the unsafe token-cell neighborhood",
        )
    return MarkerPlan(
        mode="BOX",
        gap_px=requested_gap_px,
        target_cells=target_cells,
        marker_distance_cells=distance_cells,
        reason="target size and marker distance pass the safety thresholds",
    )


def text_hint_for_bbox(
    question: str,
    target_bbox: tuple[float, float, float, float],
) -> str:
    """Add a coordinate cue without modifying image pixels."""
    x1, y1, x2, y2 = target_bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return f"{question} The target is near pixel ({cx:.0f}, {cy:.0f})."
