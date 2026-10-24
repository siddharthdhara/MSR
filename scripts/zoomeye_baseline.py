"""ZoomEye (Shen et al., EMNLP 2025) baseline on the same 208-case
CHANGED_UNIQUE benchmark as scripts/grounding_ablation.py, for direct
comparability. Training-free tree-structured active visual search --
genuinely distinct from both the raw direct-prompt baseline and the
SAM3-detect-and-recompute pipeline (ZoomEye decides where to look using
only the VLM itself, no external detector).

ZoomEye's pipeline reads images from a file path, so each case is written
to a per-row temp PNG under a tmp directory (cleaned up after each call to
avoid accumulating hundreds of files).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.zoomeye_runner import ask, load
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "zoomeye_baseline.jsonl"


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
    print("Loading ZoomEye (Qwen2.5-VL-3B backbone) ...", flush=True)
    load()
    combos = valid_combos()
    done = already_done()
    print(f"{len(combos)} combos, {len(done)} rows already done", flush=True)

    n_new = 0
    n_correct = n_stale = n_other = 0

    with tempfile.TemporaryDirectory(prefix="zoomeye_") as tmp, OUT_PATH.open("a") as f:
        tmp_dir = Path(tmp)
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
                        try:
                            ans = ask(img, pred.question_template, tmp_dir)
                            raw = ans.raw_output
                            outcome = score(raw, before_color)
                        except Exception as e:
                            raw = f"<ERROR: {type(e).__name__}: {e}>"
                            outcome = "ERROR"

                        if outcome == "CORRECT":
                            n_correct += 1
                        elif outcome == "STALE":
                            n_stale += 1
                        else:
                            n_other += 1

                        row = {
                            "row_id": rid, "status": "OK", "layout": layout_name, "predicate": pred_name,
                            "color": color_name, "decoy_size_px": size, "margin_px": margin,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "answer": raw, "outcome": outcome,
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1
                        print(f"[{n_new}] {rid} -> {raw!r} ({outcome})", flush=True)

    total = n_correct + n_stale + n_other
    print(f"\nDone. new={n_new} correct={n_correct} stale={n_stale} other={n_other} (of {total} scored)")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
