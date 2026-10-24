"""Mechanism investigation, round 2 (HANDOFF.md step 2: "deeper mechanism
work... does the regression scale with mark size/padding, or is it really
about SOMETHING being drawn on the target regardless of size?").

Follow-up 12 found marking the TARGET alone is the single strongest cause
of the regression. This asks: does the SPECIFIC VISUAL STYLE of the marker
matter, or does any visual annotation near/on the target cause it? Four
marker styles, always marking ONLY the decoy (the condition with the
strongest, cleanest effect in Follow-up 12), on the SAME 61 SAM3-found-all-4
cases used throughout Follow-ups 11-12 (original 10-combo set, not yet the
expanded 26-combo set, to keep this directly comparable to Follow-up 12's
numbers):

  - NONE:          no marker at all (replicates DECOY_ONLY's NONE baseline)
  - BOX_LABELED:   the original style -- rectangle outline + number (replicates DECOY_ONLY/ALL)
  - BOX_UNLABELED: same rectangle outline, NO number drawn
  - THIN_BOX:      rectangle outline, width=1, no padding (tighter, less visually prominent)
  - ARROW_NEARBY:  a small arrowhead pointing at the object from just outside its
                   bounding box, not overlapping/touching the object's own pixels at all

If BOX_UNLABELED and THIN_BOX still hurt as much as BOX_LABELED, that points to "any
visible rectangle drawn over/around the object" as sufficient. If ARROW_NEARBY (which
never overlaps the object's own rendered pixels) does NOT hurt, that would suggest the
mechanism is specifically about the marker OVERLAPPING/OCCLUDING the object's visual
boundary, not just proximity or being told "this is relevant."
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import ImageDraw

from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.sam3_detector import detect as sam3_detect, load as sam3_load
from ads.models.qwen25vl_runner import ask, load as qwen_load
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, row_id
from scripts.mark_density_ablation import identify_decoy_box

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "mark_style_ablation.jsonl"

MARK_COLOR = (255, 0, 255)

# Use the ORIGINAL 4-layout, 10-combo set for direct comparability with Follow-up 12's numbers.
ORIGINAL_LAYOUTS = ["L0_diagonal", "L1_horizontal_spread", "L2_vertical_spread", "L3_four_corners_ish"]


def valid_combos_original_only():
    from ads.scene_graph.layouts import make_layout_scene as mls
    out = []
    for layout_name in ORIGINAL_LAYOUTS:
        scene = mls(layout_name, seed=0)
        for pred_name, pred in PREDICATES.items():
            before = pred.unique_object(scene)
            if before is None:
                continue
            out.append((layout_name, pred_name, before.color))
    return out


def style_none(img, bbox):
    return img


def style_box_labeled(img, bbox):
    m = img.copy(); d = ImageDraw.Draw(m)
    x1, y1, x2, y2 = bbox; pad = 6
    d.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=MARK_COLOR, width=2)
    d.text((x1 - pad, max(0, y1 - pad - 14)), "1", fill=MARK_COLOR)
    return m


def style_box_unlabeled(img, bbox):
    m = img.copy(); d = ImageDraw.Draw(m)
    x1, y1, x2, y2 = bbox; pad = 6
    d.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=MARK_COLOR, width=2)
    return m


def style_thin_box(img, bbox):
    m = img.copy(); d = ImageDraw.Draw(m)
    x1, y1, x2, y2 = bbox
    d.rectangle([x1, y1, x2, y2], outline=MARK_COLOR, width=1)
    return m


def style_arrow_nearby(img, bbox):
    """A small arrowhead placed just OUTSIDE the bbox, pointing at it, never
    overlapping the object's own rendered pixels."""
    m = img.copy(); d = ImageDraw.Draw(m)
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # place arrow tip 10px above the box top, pointing down at the object
    tip_y = y1 - 10
    if tip_y < 5:
        tip_y = y2 + 10  # fallback: place below if too close to top edge
        tail_y = tip_y + 12
        d.line([(cx, tail_y), (cx, tip_y)], fill=MARK_COLOR, width=2)
        d.polygon([(cx - 4, tip_y + 6), (cx + 4, tip_y + 6), (cx, tip_y)], fill=MARK_COLOR)
    else:
        tail_y = tip_y - 12
        d.line([(cx, tail_y), (cx, tip_y)], fill=MARK_COLOR, width=2)
        d.polygon([(cx - 4, tip_y - 6), (cx + 4, tip_y - 6), (cx, tip_y)], fill=MARK_COLOR)
    return m


STYLES = {
    "NONE": style_none,
    "BOX_LABELED": style_box_labeled,
    "BOX_UNLABELED": style_box_unlabeled,
    "THIN_BOX": style_thin_box,
    "ARROW_NEARBY": style_arrow_nearby,
}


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


def score(answer: str, before_color: str) -> str:
    a = answer.lower()
    if "yellow" in a:
        return "CORRECT"
    if before_color.lower() in a:
        return "STALE"
    return "OTHER"


def main():
    print("Loading SAM3 and Qwen2.5-VL ...", flush=True)
    sam3_load()
    qwen_load()
    combos = valid_combos_original_only()
    done = already_done()
    print(f"{len(combos)} combos, {len(done)} rows already done", flush=True)

    n_new = 0
    with OUT_PATH.open("a") as f:
        for layout_name, pred_name, before_color in combos:
            pred = PREDICATES[pred_name]
            for size in SIZES:
                for margin in MARGINS:
                    scene = make_layout_scene(layout_name, seed=0)
                    cx, cy = decoy_position_for_predicate(pred_name, scene, margin=margin)
                    for color_name, color_rgb in COLORS.items():
                        base_rid = row_id(layout_name, pred_name, color_name, size, margin)
                        edited = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy,
                                               size=size, new_scene_id=base_rid)
                        after = pred.unique_object(edited)
                        decoy_obj = edited.objects[-1]
                        if after is None or after.obj_id != decoy_obj.obj_id:
                            continue

                        img = render_with_custom_color(edited, color_rgb)
                        det = sam3_detect(img)
                        if len(det.bboxes) != 4:
                            continue  # only usable if SAM3 found all 4 (same filter as Follow-up 12)

                        decoy_idx = identify_decoy_box(det.bboxes, cx, cy)
                        bbox = det.bboxes[decoy_idx]
                        base_q = pred.question_template

                        for style_name, style_fn in STYLES.items():
                            rid = f"{base_rid}|{style_name}"
                            if rid in done:
                                continue

                            marked_img = style_fn(img, bbox)
                            if style_name == "NONE":
                                q = base_q
                            else:
                                q = base_q + " I have marked 1 detected object with a magenta marker."

                            ans = ask(marked_img, q, max_new_tokens=32)
                            outcome = score(ans.raw_output, before_color)

                            row = {
                                "row_id": rid, "status": "OK", "style": style_name,
                                "layout": layout_name, "predicate": pred_name, "color": color_name,
                                "decoy_size_px": size, "margin_px": margin,
                                "ground_truth_before": before_color, "ground_truth_after": "yellow",
                                "answer": ans.raw_output, "outcome": outcome,
                            }
                            f.write(json.dumps(row) + "\n"); f.flush()
                            n_new += 1
                            print(f"[{n_new}] {rid} ({style_name}) -> {ans.raw_output!r} ({outcome})",
                                  flush=True)

    print(f"\nDone. new={n_new}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
