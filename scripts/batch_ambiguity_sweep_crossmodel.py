"""Cross-model replication of scripts/batch_ambiguity_sweep.py (HANDOFF.md
step 3: "run the SAME probe on a second model family for cross-model
evidence"). Identical scene construction, predicates, and grid; only the
model runner differs (ads/models/llava_ov_runner.py: LLaVA-OneVision-0.5B,
SigLIP+Qwen2 architecture, AnyRes preprocessing -- distinct from Qwen2.5-VL's
native-resolution ViT).

Resumable (append-only JSONL, skip-by-row_id), same schema as the Qwen run
plus a `model_id` field, written to a SEPARATE output file so neither run's
results are overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy, image_sha256
from ads.scene_graph.layouts import make_layout_scene, LAYOUTS
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.llava_ov_runner import ask, load, MODEL_ID
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "batch_ambiguity_sweep_llava_ov.jsonl"


def already_done() -> set[str]:
    done = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["row_id"])
            except Exception:
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    print(f"Loading {MODEL_ID} ...", flush=True)
    load()

    combos = valid_combos()
    print(f"{len(combos)} valid (layout,predicate) combos", flush=True)
    done = already_done()
    print(f"{len(done)} rows already completed (resuming)", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    n_new = 0
    n_fooled = 0
    n_total_new = 0
    t_start = time.time()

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
                            row = {"row_id": rid, "model_id": MODEL_ID, "layout": layout_name,
                                   "predicate": pred_name, "color": color_name, "decoy_size_px": size,
                                   "margin_px": margin, "status": "SKIPPED_INVALID_CONSTRUCTION"}
                            f.write(json.dumps(row) + "\n"); f.flush(); n_new += 1
                            continue

                        img = render_with_custom_color(edited, color_rgb)
                        t0 = time.time()
                        ans = ask(img, pred.question_template)
                        dt = time.time() - t0

                        correct = "yellow" in ans.raw_output.lower()
                        stale = before_color.lower() in ans.raw_output.lower()
                        fooled = stale and not correct

                        row = {
                            "row_id": rid, "status": "OK", "model_id": MODEL_ID,
                            "layout": layout_name, "predicate": pred_name,
                            "decoy_pos": [cx, cy], "decoy_size_px": size, "margin_px": margin,
                            "color": color_name,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "pair_transition_label": "CHANGED_UNIQUE",
                            "model_answer": ans.raw_output,
                            "model_correct_per_postedit_graph": correct,
                            "model_gave_stale_preedit_answer": fooled,
                            "image_sha256": image_sha256(img),
                            "inference_seconds": round(dt, 3),
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1; n_total_new += 1; n_fooled += int(fooled)
                        print(f"[{n_new}] {rid} -> {ans.raw_output!r} "
                              f"(correct={correct} stale={fooled}) [{dt:.2f}s]", flush=True)

                        if args.limit and n_new >= args.limit:
                            print(f"Hit --limit={args.limit}, stopping.", flush=True)
                            print(f"New rows this run: {n_new}, fooled(of scored): {n_fooled}/{n_total_new}")
                            print(f"Elapsed: {time.time()-t_start:.1f}s")
                            return

    print(f"\nDone. New rows this run: {n_new}, fooled(of scored): {n_fooled}/{n_total_new}")
    print(f"Elapsed: {time.time()-t_start:.1f}s")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
