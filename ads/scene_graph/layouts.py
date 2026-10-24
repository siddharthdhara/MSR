"""Multiple base scene layouts (TASK_LIST sec.3.3: pilot needs a "broad grid",
not one fixed scene). Each layout is deterministic and well-separated so
relational predicates (leftmost/rightmost/topmost/bottommost) have an
unambiguous, programmatically-checkable unique answer before any edit.
"""
from __future__ import annotations

import hashlib
import uuid

from ads.scene_graph.generator import Scene, SceneObject


def _stable_int(s: str) -> int:
    """Deterministic (non-randomized) integer hash for reproducible object IDs,
    unlike Python's built-in hash() which is salted per-process for strings."""
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

LAYOUTS = {
    "L0_diagonal": [
        # (shape, color, cx, cy, size)
        ("circle", "red", 120, 120, 40),
        ("square", "blue", 380, 140, 45),
        ("triangle", "green", 250, 380, 50),
    ],
    "L1_horizontal_spread": [
        ("circle", "red", 100, 256, 35),
        ("square", "blue", 250, 256, 40),
        ("triangle", "green", 400, 256, 45),
    ],
    "L2_vertical_spread": [
        ("circle", "red", 256, 90, 35),
        ("square", "blue", 256, 256, 40),
        ("triangle", "green", 256, 420, 45),
    ],
    "L3_four_corners_ish": [
        ("circle", "red", 150, 150, 35),
        ("square", "blue", 360, 150, 35),
        ("triangle", "green", 150, 360, 35),
    ],
    # Added for a larger, genuinely independent sample (session 1, continued: cross-model
    # significance recheck) -- new object arrangements, not re-seeds of L0-L3 (make_layout_scene
    # ignores `seed` for position, so re-seeding L0-L3 would not have produced new combos).
    "L4_diagonal_reversed": [
        ("circle", "red", 380, 380, 40),
        ("square", "blue", 150, 350, 45),
        ("triangle", "green", 260, 130, 50),
    ],
    "L5_tight_cluster_offcenter": [
        ("circle", "red", 160, 200, 30),
        ("square", "blue", 240, 190, 35),
        ("triangle", "green", 200, 290, 30),
    ],
    "L6_wide_diagonal": [
        ("circle", "red", 60, 80, 30),
        ("square", "blue", 452, 100, 40),
        ("triangle", "green", 256, 432, 45),
    ],
    "L7_asymmetric_spread": [
        ("circle", "red", 420, 60, 30),
        ("square", "blue", 90, 220, 40),
        ("triangle", "green", 300, 410, 35),
    ],
}


def make_layout_scene(layout_name: str, seed: int = 0, width: int = 512, height: int = 512) -> Scene:
    spec = LAYOUTS[layout_name]
    objs = []
    for i, (shape, color, cx, cy, size) in enumerate(spec):
        objs.append(SceneObject(
            obj_id=str(uuid.UUID(int=seed * 1000000 + (_stable_int(layout_name) % 900000) + i + 1)),
            shape=shape, color=color, cx=cx, cy=cy, size=size, z_order=i,
        ))
    return Scene(scene_id=f"{layout_name}-seed{seed}", width=width, height=height, objects=objs)
