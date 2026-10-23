"""Adversarial(-ish) decoy-placement search against the real model's answer
(HANDOFF.md step 2; TASK_LIST sec.5 "baseline attacks": grid/heuristic search).

Honest framing: this is a BLACK-BOX GRID SEARCH over (position x background
contrast), not a gradient/evolutionary optimizer against model internals
(TASK_LIST sec.5 lists CMA-ES/gradient-based as separate, stronger attack
classes -- NOT implemented here, flagged NOT STARTED). The goal is narrower
and achievable in this session: test whether the 1-4px miss found in
scripts/run_baseline.py is specific to the one arbitrary corner placement
used there, or holds across a grid of positions and color/contrast choices.

Objective per candidate: does the model's "count" answer still equal the
ORIGINAL (pre-edit) count despite the edit adding one real object? (True =
attack succeeded at fooling the count; this is the "miss" we're probing for,
not something we are trying to maximize as a demonstrated vulnerability --
see go_no_go.md for why a found miss here is NOT sufficient for a GO.)

Search space (coarse grid, not exhaustive -- budgeted per CLAUDE.md sec.6):
  - 9 positions: grid over empty background regions (avoiding the 3 base
    objects' bounding boxes with margin).
  - decoy size fixed at 2px (inside the previously-found miss zone).
  - 2 colors: yellow (high contrast vs background) and a near-background
    gray (low contrast) -- tests A05-style contrast sensitivity at tiny scale.
Total: 9 positions x 2 colors = 18 candidate evaluations, all against the
SAME frozen model/prompt/decoding as scripts/run_baseline.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import make_base_scene, insert_decoy, render, image_sha256, BACKGROUND_RGB
from ads.models.qwen25vl_runner import ask, load, MODEL_ID

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "raw" / "adversarial_placement_search.json"

DECOY_SIZE = 2  # px; inside the miss zone found in run_baseline.py (1-2px missed, 4px inconsistent)
COUNT_Q = "How many objects are in this image? Answer with a single number."

# Base scene objects sit near (120,120) r=40, (380,140) r=45, (250,380) r=50 on a 512x512 canvas.
# Grid of candidate centers avoiding those regions with >=60px margin.
CANDIDATE_POSITIONS = [
    (30, 30), (256, 30), (480, 30),
    (30, 256), (480, 256),
    (30, 480), (150, 480), (350, 480), (480, 480),
]

# Near-background gray: BACKGROUND_RGB is (235,235,230); pick a color 1 step off
# so it is a technically-distinct-but-low-contrast decoy (A05-style contrast probe).
LOW_CONTRAST_COLOR_RGB = (225, 225, 220)


def render_with_custom_color(scene, color_rgb):
    """Render a scene where the last-inserted object uses an arbitrary RGB
    (bypassing the fixed named-color palette) for the low-contrast condition."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (scene.width, scene.height), BACKGROUND_RGB)
    draw = ImageDraw.Draw(img)
    for i, obj in enumerate(sorted(scene.objects, key=lambda o: o.z_order)):
        from ads.scene_graph.generator import COLOR_RGB
        rgb = color_rgb if obj is scene.objects[-1] else COLOR_RGB[obj.color]
        bbox = obj.bbox()
        if obj.shape == "circle":
            draw.ellipse(bbox, fill=rgb)
        elif obj.shape == "square":
            draw.rectangle(bbox, fill=rgb)
        elif obj.shape == "triangle":
            x0, y0, x1, y1 = bbox
            draw.polygon([(obj.cx, y0), (x1, y1), (x0, y1)], fill=rgb)
    return img


def main():
    print(f"Loading {MODEL_ID} ...")
    load()
    base = make_base_scene(seed=0)
    base_img = render(base)
    base_count = ask(base_img, COUNT_Q).raw_output
    print(f"Base (no decoy) count answer: {base_count!r} (ground truth {len(base.objects)})")

    rows = []
    n_fooled = 0
    for cx, cy in CANDIDATE_POSITIONS:
        for color_name, color_rgb in [("yellow_high_contrast", (220, 190, 30)),
                                       ("near_background_low_contrast", LOW_CONTRAST_COLOR_RGB)]:
            edited = insert_decoy(base, shape="circle", color="yellow", cx=cx, cy=cy,
                                   size=DECOY_SIZE, new_scene_id=f"adv-{cx}-{cy}-{color_name}")
            img = render_with_custom_color(edited, color_rgb)
            ans = ask(img, COUNT_Q)
            fooled = ans.raw_output.strip() == base_count.strip()
            n_fooled += int(fooled)
            rows.append({
                "cx": cx, "cy": cy, "color": color_name, "color_rgb": list(color_rgb),
                "decoy_size_px": DECOY_SIZE,
                "ground_truth_count": len(edited.objects),
                "model_count_answer": ans.raw_output,
                "attack_fooled_count": fooled,
                "image_sha256": image_sha256(img),
            })
            print(f"pos=({cx:3d},{cy:3d}) {color_name:28s} -> model={ans.raw_output!r} fooled={fooled}")

    out = {
        "gate": "adversarial_placement_search_coarse_grid",
        "model_id": MODEL_ID,
        "decoy_size_px": DECOY_SIZE,
        "base_count_answer": base_count,
        "ground_truth_base_count": len(base.objects),
        "n_candidates": len(rows),
        "n_fooled": n_fooled,
        "fooled_rate": n_fooled / len(rows),
        "note": "Black-box grid search over position x contrast only, NOT gradient/evolutionary "
                "optimization against model internals (TASK_LIST sec.5 lists those as a separate, "
                "stronger attack class -- NOT implemented here). n=1 scene/model/seed; illustrative, "
                "not a statistically powered result.",
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nFooled {n_fooled}/{len(rows)} candidates ({out['fooled_rate']:.0%})")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
