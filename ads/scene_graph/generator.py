"""Minimal CLEVR-Ref+-style scene graph generator for the ADS-VLM pilot (P04/F0/F1).

This is intentionally small: a handful of rectangles/circles on a canvas, each
with a UUID, category, color, position, and size. It exists only to produce
*exact*, programmatically-checkable ground truth for the pilot collision test
and the problem-definition truth-table tests (TASK_LIST.md 1.1, 3.2).

Not a claim of a full CLEVR-Ref+ reimplementation. CLEVR-Ref+ itself
(Liu et al., CVPR 2019, arXiv:1901.00850) has its own Blender-based generator
with proper 3D rendering, shadows, and an executable query DSL; adopting it
fully is future work (TASK_LIST.md 3.1), tracked as NOT STARTED.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Literal

from PIL import Image, ImageDraw

Shape = Literal["circle", "square", "triangle"]
Color = Literal["red", "blue", "green", "yellow"]

COLOR_RGB: dict[Color, tuple[int, int, int]] = {
    "red": (200, 30, 30),
    "blue": (30, 60, 200),
    "green": (30, 160, 60),
    "yellow": (220, 190, 30),
}

BACKGROUND_RGB = (235, 235, 230)


@dataclass
class SceneObject:
    obj_id: str
    shape: Shape
    color: Color
    cx: int
    cy: int
    size: int  # half-width/radius in pixels
    z_order: int

    def bbox(self) -> tuple[int, int, int, int]:
        return (self.cx - self.size, self.cy - self.size, self.cx + self.size, self.cy + self.size)


@dataclass
class Scene:
    scene_id: str
    width: int
    height: int
    objects: list[SceneObject] = field(default_factory=list)
    parent_scene_id: str | None = None  # for edited scenes: provenance to original
    edit_op: dict | None = None  # recorded insertion/edit operation, for audit

    def to_json(self) -> dict:
        d = asdict(self)
        return d

    def content_hash(self) -> str:
        """Hash of the scene graph content (excludes scene_id so identical
        graphs under different IDs are detected as graph-identical)."""
        payload = json.dumps(
            {"width": self.width, "height": self.height,
             "objects": [asdict(o) for o in sorted(self.objects, key=lambda o: o.obj_id)]},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


def make_base_scene(width: int = 512, height: int = 512, seed: int = 0) -> Scene:
    """Deterministic small base scene: three well-separated objects."""
    objs = [
        SceneObject(obj_id=str(uuid.UUID(int=seed * 1000 + 1)), shape="circle", color="red",
                    cx=120, cy=120, size=40, z_order=0),
        SceneObject(obj_id=str(uuid.UUID(int=seed * 1000 + 2)), shape="square", color="blue",
                    cx=380, cy=140, size=45, z_order=1),
        SceneObject(obj_id=str(uuid.UUID(int=seed * 1000 + 3)), shape="triangle", color="green",
                    cx=250, cy=380, size=50, z_order=2),
    ]
    return Scene(scene_id=f"base-{seed}", width=width, height=height, objects=objs)


def insert_decoy(
    scene: Scene,
    shape: Shape,
    color: Color,
    cx: int,
    cy: int,
    size: int,
    new_scene_id: str,
) -> Scene:
    """Additive-only edit: append a new object to a copy of the scene graph.
    Pre-existing objects/pixels are untouched (CLAUDE.md sec.3, TASK_LIST 1.1/5).
    """
    new_obj = SceneObject(
        obj_id=str(uuid.uuid4()), shape=shape, color=color,
        cx=cx, cy=cy, size=size, z_order=max((o.z_order for o in scene.objects), default=-1) + 1,
    )
    edited = Scene(
        scene_id=new_scene_id,
        width=scene.width,
        height=scene.height,
        objects=list(scene.objects) + [new_obj],
        parent_scene_id=scene.scene_id,
        edit_op={"type": "insert_decoy", "new_object": asdict(new_obj)},
    )
    return edited


def render(scene: Scene) -> Image.Image:
    """Deterministic, no-antialiasing-ambiguity rendering (exact pixel control
    matters for the collision pilot). Objects drawn in z_order."""
    img = Image.new("RGB", (scene.width, scene.height), BACKGROUND_RGB)
    draw = ImageDraw.Draw(img)
    for obj in sorted(scene.objects, key=lambda o: o.z_order):
        rgb = COLOR_RGB[obj.color]
        bbox = obj.bbox()
        if obj.shape == "circle":
            draw.ellipse(bbox, fill=rgb)
        elif obj.shape == "square":
            draw.rectangle(bbox, fill=rgb)
        elif obj.shape == "triangle":
            x0, y0, x1, y1 = bbox
            draw.polygon([(obj.cx, y0), (x1, y1), (x0, y1)], fill=rgb)
    return img


def image_sha256(img: Image.Image) -> str:
    return hashlib.sha256(img.tobytes()).hexdigest()
