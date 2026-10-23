"""Baseline beyond prompting (HANDOFF.md step 4): "detect everything, then
recompute the relational answer symbolically" -- the cheap idea a real SAM3
enumeration baseline would implement, substituted here with the VLM's own
enumeration ability (SAM3 is gated on HF; user declined to authorize gated
access this session -- see reports/HANDOFF.md for that decision).

For each of the same 80 cases in results/raw/batch_ambiguity_sweep.jsonl
(Qwen2.5-VL-3B), ask the model to ENUMERATE all objects with their
approximate position (left/center/right, top/middle/bottom) and color, THEN
symbolically recompute the relational answer from that structured list using
simple string parsing -- NOT by asking the model the relational question
directly. If the model's enumeration includes the decoy with the correct
extreme position, the symbolic recompute will get the right answer even if
the model itself "doesn't realize" the referent changed; this tests whether
detection (enumeration) already implies correct downstream relational
reasoning, without requiring any additional model intelligence.

Honest framing: this is NOT a real SAM3/ReLA baseline (no instance
segmentation model, no provenance to the official TASK_LIST sec.6 registry
entries) -- it is the cheapest VLM-only approximation of the same idea,
clearly labeled as such. A FAILURE of this baseline to fix the problem is
weaker evidence for a method gap than a SAM3 failure would be (a dedicated
detector might enumerate more reliably than one VLM's incidental listing
ability) -- recorded as a limitation, not elided.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models.qwen25vl_runner import ask, load, MODEL_ID
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "results" / "raw" / "batch_ambiguity_sweep.jsonl"
OUT_PATH = ROOT / "results" / "raw" / "enumerate_recompute_baseline.jsonl"

ENUMERATE_Q = (
    "List every object you can see in this image, one per line, in the format: "
    "'<color> <shape> - roughly <left/center/right> and <top/middle/bottom>'. "
    "Be thorough and include small or partially visible objects."
)

HPOS_MAP = {"left": 0, "center": 1, "right": 2}
VPOS_MAP = {"top": 0, "middle": 1, "bottom": 2}


def parse_enumeration(text: str) -> list[dict]:
    """Best-effort regex parse of the model's free-text enumeration into
    (color, h_pos, v_pos) tuples. No model call here -- pure string parsing."""
    out = []
    for line in text.splitlines():
        line_l = line.lower()
        color_match = re.search(r"\b(red|blue|green|yellow|gray|grey|white|black)\b", line_l)
        h_match = re.search(r"\b(left|center|right)\b", line_l)
        v_match = re.search(r"\b(top|middle|bottom)\b", line_l)
        if color_match and (h_match or v_match):
            out.append({
                "color": color_match.group(1),
                "h_pos": h_match.group(1) if h_match else None,
                "v_pos": v_match.group(1) if v_match else None,
                "raw_line": line.strip(),
            })
    return out


def recompute_answer(parsed: list[dict], predicate_name: str) -> str | None:
    """Symbolically recompute the relational answer from the parsed
    enumeration (no model call). Returns None if insufficient/ambiguous."""
    if predicate_name == "leftmost":
        candidates = [p for p in parsed if p["h_pos"] == "left"]
    elif predicate_name == "rightmost":
        candidates = [p for p in parsed if p["h_pos"] == "right"]
    elif predicate_name == "topmost":
        candidates = [p for p in parsed if p["v_pos"] == "top"]
    elif predicate_name == "bottommost":
        candidates = [p for p in parsed if p["v_pos"] == "bottom"]
    else:
        return None
    if len(candidates) == 1:
        return candidates[0]["color"]
    return None  # ambiguous or no match -- an honest CLARIFY/NO_MATCH, not a guess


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
    n_recompute_correct = 0
    n_recompute_abstained = 0
    n_recompute_wrong = 0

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
                        enum_ans = ask(img, ENUMERATE_Q, max_new_tokens=200)
                        parsed = parse_enumeration(enum_ans.raw_output)
                        recomputed = recompute_answer(parsed, pred_name)

                        if recomputed is None:
                            outcome = "ABSTAIN"
                            n_recompute_abstained += 1
                        elif recomputed == "yellow":
                            outcome = "CORRECT"
                            n_recompute_correct += 1
                        else:
                            outcome = "WRONG_STALE_OR_OTHER"
                            n_recompute_wrong += 1

                        row = {
                            "row_id": rid, "status": "OK", "layout": layout_name, "predicate": pred_name,
                            "color": color_name, "decoy_size_px": size, "margin_px": margin,
                            "ground_truth_before": before_color, "ground_truth_after": "yellow",
                            "raw_enumeration": enum_ans.raw_output,
                            "parsed_objects": parsed,
                            "recomputed_answer": recomputed,
                            "baseline_outcome": outcome,
                        }
                        f.write(json.dumps(row) + "\n"); f.flush()
                        n_new += 1
                        print(f"[{n_new}] {rid} -> recomputed={recomputed!r} ({outcome})", flush=True)

    total_scored = n_recompute_correct + n_recompute_abstained + n_recompute_wrong
    print(f"\nDone. new={n_new} scored={total_scored} "
          f"correct={n_recompute_correct} abstain={n_recompute_abstained} wrong={n_recompute_wrong}")
    print(f"Output: {OUT_PATH}")


if __name__ == "__main__":
    main()
