"""Adversarial(-ish) search specifically against the SAM3+recompute pipeline
(HANDOFF.md decisive next step): does the narrow 2px/low-contrast gap found
in scripts/sam3_detect_recompute_baseline.py widen into a broader failure
region, or is it genuinely confined to that one corner?

Honest framing, same as scripts/adversarial_search.py: this is a finer-
grained BLACK-BOX GRID over (size x contrast x position), using SAM3's own
detection score as the signal, not a true gradient/evolutionary optimizer
against SAM3's internals (TASK_LIST sec.5 still distinguishes these; the
stronger attack class remains NOT STARTED). But it is meaningfully more
adversarial than the original 2x2 grid: it sweeps size continuously (1-10px)
and contrast continuously (a 5-point interpolation from background to full
yellow) at a FIXED position (the hardest layout/predicate combo already
found: L0_diagonal leftmost, margin=15, closest to the detection boundary),
rather than only the 2 extreme size/contrast levels tested before.

Objective: find the (size, contrast) boundary where SAM3's decoy-detection
rate transitions from ~0% to ~100%, to characterize the failure region's
actual shape rather than treating it as a single unexplained corner.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import decoy_position_for_predicate
from ads.models.sam3_detector import detect, load, MODEL_ID
from scripts.batch_ambiguity_sweep import render_with_custom_color

OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "raw" / "sam3_adversarial_search.json"

FULL_YELLOW = (220, 190, 30)
BG = BACKGROUND_RGB


def interpolate_color(t: float) -> tuple[int, int, int]:
    """t=0 -> background (invisible), t=1 -> full yellow (max contrast)."""
    return tuple(int(round(BG[i] + t * (FULL_YELLOW[i] - BG[i]))) for i in range(3))


def decoy_detected(img, decoy_cx, decoy_cy, decoy_size) -> tuple[bool, float]:
    """Returns (detected, best_score_near_decoy). A detection 'counts' if any
    box's center falls within decoy_size + 5px of the true decoy center --
    tight enough to not accidentally credit a base-object box."""
    det = detect(img)
    best_score = 0.0
    found = False
    for bbox, score in zip(det.bboxes, det.scores):
        bx = (bbox[0] + bbox[2]) / 2
        by = (bbox[1] + bbox[3]) / 2
        dist = ((bx - decoy_cx) ** 2 + (by - decoy_cy) ** 2) ** 0.5
        if dist < decoy_size + 5:
            found = True
            best_score = max(best_score, score)
    return found, best_score


def main():
    print(f"Loading {MODEL_ID} ...", flush=True)
    load()

    scene = make_layout_scene("L0_diagonal", seed=0)
    cx, cy = decoy_position_for_predicate("leftmost", scene, margin=15)

    sizes = [1, 2, 3, 4, 5, 6, 8, 10]
    contrasts = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]  # 0=invisible(background), 1=full contrast

    rows = []
    for size in sizes:
        for t in contrasts:
            color = interpolate_color(t)
            edited = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy,
                                   size=size, new_scene_id=f"adv-{size}-{t}")
            img = render_with_custom_color(edited, color)
            detected, score = decoy_detected(img, cx, cy, size)
            rows.append({
                "decoy_size_px": size, "contrast_t": t, "color_rgb": list(color),
                "detected": detected, "score": round(score, 4),
            })
            print(f"size={size:2d} contrast_t={t:.1f} color={color} -> detected={detected} score={score:.3f}",
                  flush=True)

    out = {
        "gate": "F2_adversarial_boundary_search_sam3",
        "model_id": MODEL_ID,
        "fixed_layout": "L0_diagonal", "fixed_predicate": "leftmost", "fixed_margin": 15,
        "note": "Fine-grained (size x contrast) boundary search at a FIXED position, using SAM3's own "
                "score as signal. Not a true gradient/evolutionary optimizer (TASK_LIST sec.5) -- a "
                "finer grid than the original 2x2 sweep, meant to characterize the failure region's "
                "shape (a sharp threshold vs a broad gradual one) rather than treat it as one "
                "unexplained corner.",
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    n_detected = sum(r["detected"] for r in rows)
    print(f"\nDetected in {n_detected}/{len(rows)} (size,contrast) cells")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
