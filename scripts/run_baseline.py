"""F2 continuation: real behavioral-collision test (TASK_LIST sec.4 Gate F2 /
CLAUDE.md sec.3 "realized model failures" evidence class).

For each pilot original/edited pair (additive decoy insertion, same pairs as
scripts/find_collisions.py), run the ACTUAL Qwen2.5-VL-3B-Instruct model
(greedy decoding, frozen prompt) on two questions:
  Q1 (count): "How many objects are in this image? Answer with a single number."
  Q2 (enumerate): "List the color and shape of every object in this image."

Record the model's literal answer for original vs edited scene at each decoy
size. This tests whether a processor-level near-collision (established in the
F0/F1 pilot: no exact collisions, but small decoys produce tiny perturbations)
still produces a BEHAVIORAL collision -- i.e. the model's answer fails to
reflect the inserted object despite the processor seeing a different tensor.

This is NOT a baseline method in the TASK_LIST sec.6 sense (no tiling/SAM3/
active-vision comparison yet) -- it is the single cheapest possible "direct
prompt" reference point, explicitly the first row TASK_LIST sec.7/11 asks for
("direct default VLM"). Framed honestly as a partial F2 step, not the full gate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import make_base_scene, insert_decoy, render, image_sha256
from ads.models.qwen25vl_runner import ask, load, MODEL_ID

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "raw" / "pilot_baseline_qwen_direct_prompt.json"

QUESTIONS = {
    "count": "How many objects are in this image? Answer with a single number.",
    "enumerate": "List the color and shape of every object you see in this image, one per line.",
}

DECOY_SIZES = [1, 2, 4, 8, 16, 32, 64]  # px, native 512x512 canvas; covers the F1-tested range
DECOY_POS = (450, 450)


def main():
    print(f"Loading {MODEL_ID} ...")
    t0 = time.time()
    load()
    print(f"Loaded in {time.time()-t0:.1f}s")

    base = make_base_scene(seed=0)
    base_img = render(base)

    rows = []

    base_answers = {k: ask(base_img, q) for k, q in QUESTIONS.items()}
    print("ORIGINAL (3 objects, no decoy):")
    for k, a in base_answers.items():
        print(f"  [{k}] -> {a.raw_output!r}")

    for size in DECOY_SIZES:
        edited = insert_decoy(
            base, shape="circle", color="yellow", cx=DECOY_POS[0], cy=DECOY_POS[1], size=size,
            new_scene_id=f"behav-e{size}",
        )
        edited_img = render(edited)
        edited_answers = {k: ask(edited_img, q) for k, q in QUESTIONS.items()}
        print(f"\nEDITED decoy_size={size}px (4 objects, ground truth):")
        for k, a in edited_answers.items():
            print(f"  [{k}] -> {a.raw_output!r}")

        rows.append({
            "decoy_size_px": size,
            "decoy_pos": list(DECOY_POS),
            "ground_truth_object_count_original": len(base.objects),
            "ground_truth_object_count_edited": len(edited.objects),
            "original_image_sha256": image_sha256(base_img),
            "edited_image_sha256": image_sha256(edited_img),
            "answers_original": {k: v.raw_output for k, v in base_answers.items()},
            "answers_edited": {k: v.raw_output for k, v in edited_answers.items()},
            "grid_thw_original": list(base_answers["count"].image_grid_thw),
            "grid_thw_edited": list(edited_answers["count"].image_grid_thw),
        })

    out = {
        "gate": "F2_partial_direct_prompt_behavioral",
        "model_id": MODEL_ID,
        "decoding": "greedy (do_sample=False), max_new_tokens=64, frozen prompt template",
        "questions": QUESTIONS,
        "note": "This is the cheapest 'direct default VLM' reference point only. "
                "No tiling/SAM3/ambiguity-prompt/active-vision baseline run yet. "
                "n=1 scene family, n=1 model, n=1 seed -- no statistics, no CI, "
                "illustrative pilot evidence only.",
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
