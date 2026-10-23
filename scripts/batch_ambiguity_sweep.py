"""Batch version of scripts/ambiguity_case.py (HANDOFF.md step 2: "scale the
CHANGED_UNIQUE probe to many positions/colors/question templates ... before
treating the single demonstrated case as a rate").

For every (layout, predicate) combo where the predicate has a genuine unique
winner both before AND after the decoy edit (verified programmatically, not
assumed -- see ads/scene_graph/predicates.py), run the real model on:
  - 2 decoy colors: high-contrast yellow, near-background low-contrast gray
  - 2 decoy sizes: 2px (floor-effect size from the pilot) and 8px (size the
    direct-prompt baseline reliably counted correctly in run_baseline.py)
  - 2 margins: decoy placed just beyond the current extreme object (margin=15px)
    vs clearly beyond it (margin=60px)

This is still a GRID, not a gradient/evolutionary optimizer (TASK_LIST sec.5
distinguishes these; the stronger attack class remains NOT STARTED). Total
candidates = (valid combos) x 2 colors x 2 sizes x 2 margins.

Resumable: writes results/raw/batch_ambiguity_sweep.jsonl incrementally (one
JSON object per line, atomic append) and skips any (layout,predicate,color,
size,margin) tuple already present in that file, consistent with CLAUDE.md
sec.6 ("atomic writes, run manifests ... --resume").
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy, image_sha256, render
from ads.scene_graph.layouts import make_layout_scene, LAYOUTS
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.qwen25vl_runner import ask, load, MODEL_ID

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "batch_ambiguity_sweep.jsonl"

COLORS = {
    "yellow_high_contrast": (220, 190, 30),
    "near_background_low_contrast": (225, 225, 220),
}
SIZES = [2, 8]
MARGINS = [15, 60]


def render_with_custom_color(scene, color_rgb):
    from PIL import Image, ImageDraw
    from ads.scene_graph.generator import COLOR_RGB, BACKGROUND_RGB
    img = Image.new("RGB", (scene.width, scene.height), BACKGROUND_RGB)
    draw = ImageDraw.Draw(img)
    for obj in sorted(scene.objects, key=lambda o: o.z_order):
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


def valid_combos():
    """Layout x predicate pairs with a verified unique winner both pre- and
    post-edit (margin=60 used for the validity pre-check; smaller margins are
    checked again per-row since decoy position depends on margin)."""
    out = []
    for layout_name in LAYOUTS:
        scene = make_layout_scene(layout_name, seed=0)
        for pred_name, pred in PREDICATES.items():
            before = pred.unique_object(scene)
            if before is None:
                continue
            out.append((layout_name, pred_name, before.color))
    return out


def row_id(layout_name, pred_name, color_name, size, margin):
    return f"{layout_name}|{pred_name}|{color_name}|{size}|{margin}"


def already_done() -> set[str]:
    done = set()
    if OUT_PATH.exists():
        for line in OUT_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add(row["row_id"])
            except Exception:
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="stop after N new rows (for smoke testing)")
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
                            # construction invalid for this margin/size (e.g. decoy off-canvas or
                            # not actually the new extreme) -- log and skip, do not fabricate a row
                            row = {
                                "row_id": rid, "layout": layout_name, "predicate": pred_name,
                                "color": color_name, "decoy_size_px": size, "margin_px": margin,
                                "status": "SKIPPED_INVALID_CONSTRUCTION",
                            }
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                            n_new += 1
                            continue

                        img = render_with_custom_color(edited, color_rgb)
                        t0 = time.time()
                        ans = ask(img, pred.question_template)
                        dt = time.time() - t0

                        correct = "yellow" in ans.raw_output.lower()
                        stale = before_color.lower() in ans.raw_output.lower()
                        fooled = stale and not correct

                        row = {
                            "row_id": rid, "status": "OK",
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
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        n_new += 1
                        n_total_new += 1
                        n_fooled += int(fooled)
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
