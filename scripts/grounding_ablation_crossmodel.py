"""Cross-model replication of scripts/grounding_ablation.py (HANDOFF.md
step 2: "test the SAME grounding ablation on a 3rd/different model family
... the single most important remaining gap"). Identical 80-case
construction, identical SAM3 detections/marks, only the VLM differs:
llava-hf/llava-onevision-qwen2-0.5b-ov-hf (ads/models/llava_ov_runner.py),
already used for the earlier cross-model counting/staleness replication.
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
from ads.models.llava_ov_runner import ask, load as llava_load, MODEL_ID
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id
from scripts.sam3_grounded_vlm_baseline import draw_marks

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "grounding_ablation_llava_ov.jsonl"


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
    print(f"Loading SAM3 and {MODEL_ID} ...", flush=True)
    sam3_load()
    llava_load()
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
                        decoy_marked = len(det.bboxes) == 4

                        base_q = pred.question_template
                        ans_ungrounded = ask(img, base_q, max_new_tokens=32)

                        marked_img = draw_marks(img, det.bboxes)
                        grounded_q = (
                            f"{base_q} I have marked {len(det.bboxes)} detected object(s) with "
                            f"numbered magenta boxes."
                        )
                        ans_grounded = ask(marked_img, grounded_q, max_new_tokens=32)

                        row = {
                            "row_id": rid, "status": "OK", "model_id": MODEL_ID,
                            "layout": layout_name, "predicate": pred_name,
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
