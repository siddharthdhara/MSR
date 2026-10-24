"""Clean, controlled ablation (go_no_go.md F3: "a cleaner matched ablation
comparing grounded vs. ungrounded prompting on identical cases" -- the one
gap flagged after Follow-up 10). Same 80 cases, SAME base question text in
both conditions, run back-to-back in one script so model/seed/decoding are
identical and only the grounding manipulation varies:

  - UNGROUNDED: raw image, exact predicate.question_template (same question
    used throughout Follow-ups 2-5), no marks, no mention of SAM3.
  - GROUNDED: SAM3-detected boxes drawn as numbered marks, SAME base
    question text, with one added sentence pointing at the marks.

This isolates the grounding manipulation as the only difference between
conditions, unlike the earlier cross-script comparison (Follow-up 2 used a
different question than Follow-up 10's "Using ONLY the marked objects..."
framing). Both conditions always use the real SAM3 detections (grounded
condition draws them; ungrounded condition detects them only to log
n_sam3_boxes for stratification, never shows them to the model).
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
OUT_PATH = ROOT / "results" / "raw" / "grounding_ablation.jsonl"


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
    combos = valid_combos()
    done = already_done()
    print(f"{len(combos)} combos, {len(done)} already done", flush=True)

    n_new = 0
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
                        det = sam3_detect(img)
                        decoy_marked = len(det.bboxes) == 4  # SAM3 found all 4 incl. decoy

                        base_q = pred.question_template

                        # Condition A: ungrounded, exact same question as Follow-ups 2-5
                        ans_ungrounded = ask(img, base_q, max_new_tokens=32)

                        # Condition B: grounded, same base question + one pointer sentence AFTER it.
                        # NOTE: a careful spot-check (results/raw/grounding_ablation_phrasing_check.json
                        # and results/raw/grounding_ablation_phrasing_check2.json) found that ANY
                        # preamble sentence of the form "I have marked N detected object(s) with
                        # numbered red boxes." placed BEFORE the question reproducibly causes wrong
                        # answers on this exact image/question, REGARDLESS of whether the marks
                        # themselves are correct -- even "the marked objects" with no count, with
                        # the count, etc. The SAME sentence placed AFTER the question, or a much
                        # shorter "Note the red boxes." preamble, does not cause this. This is a real,
                        # reproducible (2/2 trials, deterministic greedy decoding) prompt-ordering
                        # sensitivity, not a one-off fluke -- but it is a confound for THIS ablation's
                        # purpose (isolating the effect of marks on the image), so the pointer sentence
                        # is placed after the question to avoid it.
                        marked_img = draw_marks(img, det.bboxes)
                        grounded_q = (
                            f"{base_q} I have marked {len(det.bboxes)} detected object(s) with "
                            f"numbered magenta boxes."
                        )
                        ans_grounded = ask(marked_img, grounded_q, max_new_tokens=32)

                        row = {
                            "row_id": rid, "status": "OK", "layout": layout_name, "predicate": pred_name,
                            "color": color_name, "decoy_size_px": size, "margin_px": margin,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "sam3_found_decoy": decoy_marked, "n_sam3_boxes": len(det.bboxes),
                            "answer_ungrounded": ans_ungrounded.raw_output,
                            "outcome_ungrounded": score(ans_ungrounded.raw_output, before_color),
                            "answer_grounded": ans_grounded.raw_output,
                            "outcome_grounded": score(ans_grounded.raw_output, before_color),
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1
                        print(f"[{n_new}] {rid} | ungrounded={ans_ungrounded.raw_output!r} "
                              f"({row['outcome_ungrounded']}) | grounded={ans_grounded.raw_output!r} "
                              f"({row['outcome_grounded']}) | sam3_found_decoy={decoy_marked}", flush=True)

    print(f"\nDone. new={n_new}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
