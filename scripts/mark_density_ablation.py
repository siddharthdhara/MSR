"""Mechanism investigation (HANDOFF.md step 1): WHY does grounding hurt
relational-reasoning accuracy (Follow-up 11)? Is it the number of marks
drawn, or specifically whether the decoy itself is marked?

Same 61 cases as Follow-up 11 where SAM3 correctly found all 4 objects
(the only cases where a "mark the decoy or not" manipulation is even
possible), same frozen question, same magenta MARK_COLOR (bug-fixed, not
colliding with the scene palette). Four conditions per case:

  - NONE:        no marks at all (replicates the ungrounded condition)
  - DECOY_ONLY:  mark only the decoy's box
  - OTHERS_ONLY: mark the 3 non-decoy boxes, leave the decoy unmarked
  - ALL:         mark all 4 boxes (replicates the grounded condition)

If accuracy drops mainly with ALL and OTHERS_ONLY but stays high with NONE
and DECOY_ONLY, that would suggest marking *irrelevant* objects distracts
attention away from the correct (sometimes unmarked, sometimes marked)
answer. If DECOY_ONLY alone already hurts, marking the TARGET itself is
somehow confusing. If the effect scales smoothly with number of marks
(NONE < DECOY_ONLY/OTHERS_ONLY(1 mark each in a 3-vs-1 sense, not directly
comparable count-wise) < ALL), that points to a general "visual clutter"
mechanism rather than anything decoy-specific.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.sam3_detector import detect as sam3_detect, load as sam3_load
from ads.models.qwen25vl_runner import ask, load as qwen_load
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id
from scripts.sam3_grounded_vlm_baseline import draw_marks

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "mark_density_ablation.jsonl"

CONDITIONS = ["NONE", "DECOY_ONLY", "OTHERS_ONLY", "ALL"]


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


def identify_decoy_box(bboxes, decoy_cx, decoy_cy):
    """Which of SAM3's boxes corresponds to the real decoy, by nearest box
    center to the known decoy location (ground truth, not inferred)."""
    best_i, best_d = None, float("inf")
    for i, bb in enumerate(bboxes):
        bx, by = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        d = ((bx - decoy_cx) ** 2 + (by - decoy_cy) ** 2) ** 0.5
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def main():
    print("Loading SAM3 and Qwen2.5-VL ...", flush=True)
    sam3_load()
    qwen_load()
    combos = valid_combos()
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
                            continue  # invalid construction, skip (not logged per-condition)

                        img = render_with_custom_color(edited, color_rgb)
                        det = sam3_detect(img)
                        if len(det.bboxes) != 4:
                            continue  # only cases where SAM3 found all 4 are usable for this ablation

                        decoy_idx = identify_decoy_box(det.bboxes, cx, cy)
                        base_q = pred.question_template

                        for cond in CONDITIONS:
                            rid = f"{base_rid}|{cond}"
                            if rid in done:
                                continue

                            if cond == "NONE":
                                boxes_to_mark = []
                            elif cond == "DECOY_ONLY":
                                boxes_to_mark = [det.bboxes[decoy_idx]]
                            elif cond == "OTHERS_ONLY":
                                boxes_to_mark = [bb for i, bb in enumerate(det.bboxes) if i != decoy_idx]
                            else:  # ALL
                                boxes_to_mark = det.bboxes

                            if boxes_to_mark:
                                marked_img = draw_marks(img, boxes_to_mark)
                                q = (f"{base_q} I have marked {len(boxes_to_mark)} detected object(s) "
                                     f"with numbered magenta boxes.")
                            else:
                                marked_img = img
                                q = base_q

                            ans = ask(marked_img, q, max_new_tokens=32)
                            outcome = score(ans.raw_output, before_color)

                            row = {
                                "row_id": rid, "status": "OK", "condition": cond,
                                "layout": layout_name, "predicate": pred_name, "color": color_name,
                                "decoy_size_px": size, "margin_px": margin,
                                "ground_truth_before": before_color, "ground_truth_after": "yellow",
                                "n_marks_shown": len(boxes_to_mark),
                                "answer": ans.raw_output, "outcome": outcome,
                            }
                            f.write(json.dumps(row) + "\n"); f.flush()
                            n_new += 1
                            print(f"[{n_new}] {rid} ({cond}, {len(boxes_to_mark)} marks) -> "
                                  f"{ans.raw_output!r} ({outcome})", flush=True)

    print(f"\nDone. new={n_new}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
