"""Relational predicates with a programmatically-checkable unique answer
(TASK_LIST sec.1.1: "write a formal mapping from semantic scene graph to
output action and correctness metric"). Each predicate returns the unique
object satisfying it, or None if not unique/not applicable -- used both to
construct valid CHANGED_UNIQUE edits and to compute ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ads.scene_graph.generator import Scene, SceneObject


@dataclass
class Predicate:
    name: str
    question_template: str  # formatted with nothing extra; self-contained
    key_fn: Callable[[SceneObject], float]  # value to minimize for "leftmost"-style predicates
    minimize: bool  # True: leftmost/topmost (min key); False: rightmost/bottommost (max key)

    def unique_object(self, scene: Scene) -> SceneObject | None:
        objs = scene.objects
        if not objs:
            return None
        values = [self.key_fn(o) for o in objs]
        target = min(values) if self.minimize else max(values)
        winners = [o for o, v in zip(objs, values) if v == target]
        return winners[0] if len(winners) == 1 else None


PREDICATES: dict[str, Predicate] = {
    "leftmost": Predicate(
        name="leftmost",
        question_template="What color is the leftmost object in this image? Answer with a single color word.",
        key_fn=lambda o: o.cx, minimize=True,
    ),
    "rightmost": Predicate(
        name="rightmost",
        question_template="What color is the rightmost object in this image? Answer with a single color word.",
        key_fn=lambda o: o.cx, minimize=False,
    ),
    "topmost": Predicate(
        name="topmost",
        question_template="What color is the topmost object in this image? Answer with a single color word.",
        key_fn=lambda o: o.cy, minimize=True,
    ),
    "bottommost": Predicate(
        name="bottommost",
        question_template="What color is the bottommost (lowest) object in this image? Answer with a single color word.",
        key_fn=lambda o: o.cy, minimize=False,
    ),
}


def decoy_position_for_predicate(pred_name: str, scene: Scene, margin: int = 30) -> tuple[int, int]:
    """Pick a position that, if the decoy is seen, makes it the new unique
    winner of `pred_name` -- i.e. strictly beyond the current extreme object
    on the relevant axis, in an empty region of the canvas."""
    pred = PREDICATES[pred_name]
    objs = scene.objects
    if pred_name == "leftmost":
        extreme_cx = min(o.cx - o.size for o in objs)
        return (max(extreme_cx - margin - 10, 5), 256)
    if pred_name == "rightmost":
        extreme_cx = max(o.cx + o.size for o in objs)
        return (min(extreme_cx + margin + 10, scene.width - 5), 256)
    if pred_name == "topmost":
        extreme_cy = min(o.cy - o.size for o in objs)
        return (256, max(extreme_cy - margin - 10, 5))
    if pred_name == "bottommost":
        extreme_cy = max(o.cy + o.size for o in objs)
        return (256, min(extreme_cy + margin + 10, scene.height - 5))
    raise ValueError(pred_name)
