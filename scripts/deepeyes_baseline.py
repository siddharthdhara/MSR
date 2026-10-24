"""DeepEyes-7B (Apache-2.0) on the same 208 CHANGED_UNIQUE cases. Backbone is Qwen2.5-VL-7B-based (RL-trained),
NOT the 3B model of the main experiments: compare against other methods only with that caveat.
Resumable JSONL. Uses the main .venv (transformers 5.16)."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models import deepeyes_runner as D
from scripts.batch_ambiguity_sweep import render_with_custom_color, COLORS, SIZES, MARGINS, valid_combos, row_id

OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "deepeyes_baseline.jsonl"

def score(ans, before):
    if ans is None: return "NO_ANSWER"
    a = ans.lower()
    return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")

def main():
    D.load()
    done = set()
    if OUT.exists():
        done = {json.loads(l)["row_id"] for l in OUT.read_text().splitlines() if l.strip()}
    n = 0
    with OUT.open("a") as f:
        for layout, pred_name, before in valid_combos():
            pred = PREDICATES[pred_name]
            for size in SIZES:
                for margin in MARGINS:
                    scene = make_layout_scene(layout, seed=0)
                    cx, cy = decoy_position_for_predicate(pred_name, scene, margin=margin)
                    for cname, rgb in COLORS.items():
                        rid = row_id(layout, pred_name, cname, size, margin)
                        if rid in done: continue
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = render_with_custom_color(ed, rgb)
                        try:
                            r = D.ask(img, pred.question_template)
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pred_name,
                                   "color": cname, "decoy_size_px": size, "margin_px": margin,
                                   "ground_truth_before": before, "ground_truth_after": "yellow",
                                   "answer": r.answer, "outcome": score(r.answer, before),
                                   "n_tool_calls": r.n_tool_calls, "bboxes": r.bboxes, "transcript": r.transcript[:3000]}
                        except Exception as e:
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} -> {row.get('answer')!r} {row.get('outcome')} tools={row.get('n_tool_calls')}", flush=True)
if __name__ == "__main__":
    main()
