"""The strongest baseline not yet tried against the CHANGED_UNIQUE dissociation
finding (user-approved direction: "push on the dissociation finding" rather
than accept NO-GO on the collision story outright).

Prior baselines tested:
  - direct VLM prompt (fails on low-contrast decoys)
  - VLM + ambiguity/carefulness prompt (still fails)
  - VLM enumerate-then-symbolic-recompute (12.5% correct -- bypasses the VLM's
    own relational reasoning entirely via Python string parsing)
  - SAM3 detect + symbolic recompute (76-87.5% correct -- ALSO bypasses the
    VLM's relational reasoning entirely; a dedicated detector plus pure code
    does the work, not the VLM)

What's NOT yet tested: does the VLM ITSELF correctly answer the relational
question when given real SAM3 detections as explicit visual grounding (set-
of-marks prompting: draw numbered boxes on the image at SAM3's real detected
locations, then ask the SAME relational question, referencing the marks).
This isolates whether the failure is (a) a visual-perception gap, which
grounding should fix, or (b) a deeper failure to USE correct object-location
information when reasoning about relations, which grounding would NOT fix
even with perfect detections handed to the model.

If grounded prompting ALSO fails to fix the stale-answer problem, that is
much stronger evidence of a genuine VLM reasoning gap (not a detection gap)
than anything found so far -- and reopens the case for a method, since the
fix would need to be a reasoning-level intervention, not "run a detector."
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import ImageDraw

from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.sam3_detector import detect as sam3_detect, load as sam3_load
from ads.models.qwen25vl_runner import ask, load as qwen_load
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "sam3_grounded_vlm_baseline.jsonl"

KNOWN_COLORS = dict(COLOR_RGB)
KNOWN_COLORS["yellow_high_contrast"] = (220, 190, 30)
KNOWN_COLORS["near_background_low_contrast"] = (225, 225, 220)
KNOWN_COLORS["background"] = BACKGROUND_RGB


def dominant_color_name(img, bbox) -> str:
    x1, y1, x2, y2 = bbox
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    cx = max(0, min(img.width - 1, cx))
    cy = max(0, min(img.height - 1, cy))
    px = img.getpixel((cx, cy))
    best_name, best_dist = None, float("inf")
    for name, rgb in KNOWN_COLORS.items():
        d = sum((a - b) ** 2 for a, b in zip(px, rgb))
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


MARK_COLOR = (255, 0, 255)  # magenta -- NOT one of the scene palette colors
# NOTE (found via careful spot-check, see results/raw/grounding_ablation_phrasing_check*.json and
# the diagnostic isolating marks-only vs text-only vs both): the ORIGINAL mark color, red (255,0,0),
# collided with the scene's own "red" object color and caused the model to answer "Red" (the marker
# color / a confused reference to the marked red circle) instead of the correct relational answer,
# REGARDLESS of any accompanying text -- a genuine visual-confound bug in this script, not a VLM
# reasoning finding. Switched to magenta, which does not appear in COLOR_RGB (red/blue/green/yellow)
# or the custom decoy colors used in this sweep, to remove the confound.


def draw_marks(img, bboxes):
    """Set-of-marks style grounding: draw a numbered box (in a color NOT used
    by any scene object, to avoid a mark-color/object-color confound -- see
    MARK_COLOR note above) around each SAM3 detection directly on the image,
    so the VLM sees explicit visual evidence of every detected region
    (including ones it might otherwise overlook), not just a text list."""
    marked = img.copy()
    draw = ImageDraw.Draw(marked)
    for i, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox
        pad = 6
        draw.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=MARK_COLOR, width=2)
        draw.text((x1 - pad, max(0, y1 - pad - 14)), str(i + 1), fill=MARK_COLOR)
    return marked


def already_done() -> set[str]:
    done = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text().splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["row_id"])
                except Exception:
                    pass
    return done


def main():
    print("Loading SAM3 and Qwen2.5-VL ...", flush=True)
    sam3_load()
    qwen_load()
    combos = valid_combos()
    done = already_done()
    print(f"{len(combos)} combos, {len(done)} already done", flush=True)

    n_new = 0
    n_correct = n_wrong_or_abstain = 0

    with OUT_PATH.open("a") as f:
        for layout_name, pred_name, before_color in combos:
            pred = PREDICATES[pred_name]
            for size in SIZES:
                for margin in MARGINS:
                    scene = make_layout_scene(layout_name, seed=0)
                    cx, cy = decoy_position_for_predicate(pred_name, scene, margin=margin)
                    for color_name, color_rgb in COLORS.items():
                        rid = row_id(layout_name, pred_name, color_name, size, margin)
                        if rid in done:
                            continue
                        edited = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy,
                                               size=size, new_scene_id=rid)
                        after = pred.unique_object(edited)
                        decoy_obj = edited.objects[-1]
                        if after is None or after.obj_id != decoy_obj.obj_id:
                            row = {"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}
                            f.write(json.dumps(row) + "\n"); f.flush(); n_new += 1
                            continue

                        img = render_with_custom_color(edited, color_rgb)
                        det = sam3_detect(img)  # real SAM3 detections, same as the symbolic-recompute baseline
                        marked_img = draw_marks(img, det.bboxes)

                        n_boxes = len(det.bboxes)
                        box_colors = [dominant_color_name(img, bb) for bb in det.bboxes]
                        q = (
                            f"I have marked {n_boxes} detected object(s) in this image with numbered red "
                            f"boxes. Using ONLY the marked objects, answer: {pred.question_template}"
                        )
                        ans = ask(marked_img, q, max_new_tokens=32)

                        correct = "yellow" in ans.raw_output.lower()
                        stale = before_color.lower() in ans.raw_output.lower() and not correct
                        outcome = "CORRECT" if correct else ("STALE" if stale else "OTHER")
                        if correct:
                            n_correct += 1
                        else:
                            n_wrong_or_abstain += 1

                        row = {
                            "row_id": rid, "status": "OK", "layout": layout_name, "predicate": pred_name,
                            "color": color_name, "decoy_size_px": size, "margin_px": margin,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "n_sam3_boxes": n_boxes, "sam3_box_colors": box_colors,
                            "vlm_answer": ans.raw_output, "baseline_outcome": outcome,
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1
                        print(f"[{n_new}] {rid} -> {n_boxes} marks, VLM says {ans.raw_output!r} ({outcome})",
                              flush=True)

    print(f"\nDone. new={n_new} correct={n_correct} wrong_or_other={n_wrong_or_abstain}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
