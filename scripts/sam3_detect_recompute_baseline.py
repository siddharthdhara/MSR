"""Real SAM3 detect+recompute baseline, mirroring
scripts/florence2_detect_recompute_baseline.py exactly (same color-lookup,
same recompute logic, same 80-case construction) for direct comparability.
This is the TASK_LIST-specified comparison that was blocked pending gated
HF access; see ads/models/sam3_detector.py and reports/HANDOFF.md for the
access-provisioning history.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.sam3_detector import detect, load, MODEL_ID
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "raw" / "sam3_detect_recompute_baseline.jsonl"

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


def box_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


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
    print(f"Loading {MODEL_ID} ...", flush=True)
    load()
    combos = valid_combos()
    done = already_done()
    print(f"{len(combos)} combos, {len(done)} already done", flush=True)

    n_new = 0
    n_correct = n_abstain = n_wrong = 0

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
                        det = detect(img)

                        box_colors = [dominant_color_name(img, bb) for bb in det.bboxes]
                        valid = [(bb, c) for bb, c in zip(det.bboxes, box_colors) if c != "background"]

                        if not valid:
                            recomputed = None
                        else:
                            centers = [(box_center(bb), c) for bb, c in valid]
                            if pred_name == "leftmost":
                                key = lambda t: t[0][0]; want_min = True
                            elif pred_name == "rightmost":
                                key = lambda t: t[0][0]; want_min = False
                            elif pred_name == "topmost":
                                key = lambda t: t[0][1]; want_min = True
                            else:
                                key = lambda t: t[0][1]; want_min = False
                            best = min(centers, key=key) if want_min else max(centers, key=key)
                            recomputed = best[1]
                        normalized = "yellow" if recomputed in ("yellow_high_contrast", "near_background_low_contrast") else recomputed

                        if normalized is None:
                            outcome = "ABSTAIN"; n_abstain += 1
                        elif normalized == "yellow":
                            outcome = "CORRECT"; n_correct += 1
                        else:
                            outcome = "WRONG_STALE_OR_OTHER"; n_wrong += 1

                        row = {
                            "row_id": rid, "status": "OK", "layout": layout_name, "predicate": pred_name,
                            "color": color_name, "decoy_size_px": size, "margin_px": margin,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "n_boxes_detected": len(det.bboxes), "n_boxes_valid_nonbackground": len(valid),
                            "detected_bboxes": det.bboxes, "detected_scores": det.scores,
                            "detected_box_colors": box_colors,
                            "recomputed_answer": normalized,
                            "baseline_outcome": outcome,
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1
                        print(f"[{n_new}] {rid} -> {len(det.bboxes)} boxes, recomputed={normalized!r} ({outcome})",
                              flush=True)

    total = n_correct + n_abstain + n_wrong
    print(f"\nDone. new={n_new} scored={total} correct={n_correct} abstain={n_abstain} wrong={n_wrong}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
