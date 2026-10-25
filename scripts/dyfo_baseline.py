"""DyFo (CVPR 2025), Qwen2-VL-7B-Instruct + Lang-SAM expert, MCTS on the same 208 CHANGED_UNIQUE cases (case enumeration/rendering/row schema copied from scripts/vstar_baseline.py).
Run with .venv_dyfo. answer = DyFo's weighted-vote answer over the MCTS tree; direct_answer = same Qwen2-VL-7B on the original image (matched control).
Resumable JSONL -> results/raw/dyfo_baseline.jsonl."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models import dyfo_runner as M
from PIL import Image, ImageDraw
COLORS = {"yellow_high_contrast": (220, 190, 30), "near_background_low_contrast": (225, 225, 220)}
SIZES, MARGINS = [2, 8], [15, 60]

def render_with_custom_color(scene, color_rgb):
    img = Image.new("RGB", (scene.width, scene.height), BACKGROUND_RGB); d = ImageDraw.Draw(img)
    for obj in sorted(scene.objects, key=lambda o: o.z_order):
        rgb = color_rgb if obj is scene.objects[-1] else COLOR_RGB[obj.color]; bb = obj.bbox()
        if obj.shape == "circle": d.ellipse(bb, fill=rgb)
        elif obj.shape == "square": d.rectangle(bb, fill=rgb)
        else:
            x0, y0, x1, y1 = bb; d.polygon([(obj.cx, y0), (x1, y1), (x0, y1)], fill=rgb)
    return img

def valid_combos():
    out = []
    for ln in __import__("ads.scene_graph.layouts", fromlist=["LAYOUTS"]).LAYOUTS:
        sc = make_layout_scene(ln, seed=0)
        for pn, p in PREDICATES.items():
            b = p.unique_object(sc)
            if b is not None: out.append((ln, pn, b.color))
    return out

def row_id(l, p, c, s, m): return f"{l}|{p}|{c}|{s}|{m}"
def score(a, before):
    if a is None: return "NO_ANSWER"
    a = a.lower(); return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "dyfo_baseline.jsonl"

def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None   # smoke test: first N cases
    import time, torch
    for _try in range(200):  # GPU is shared with other jobs: wait for memory instead of failing
        try: M.load(); break
        except torch.OutOfMemoryError:
            M._s.clear(); import gc; gc.collect(); torch.cuda.empty_cache(); print('OOM at load, retrying in 30s', flush=True); time.sleep(30)
    done = set()
    if OUT.exists(): done = {json.loads(l)["row_id"] for l in OUT.read_text().splitlines() if l.strip()}
    n = 0
    with OUT.open("a") as f:
        for layout, pn, before in valid_combos():
            pred = PREDICATES[pn]
            for size in SIZES:
                for margin in MARGINS:
                    scene = make_layout_scene(layout, seed=0)
                    cx, cy = decoy_position_for_predicate(pn, scene, margin=margin)
                    for cname, rgb in COLORS.items():
                        rid = row_id(layout, pn, cname, size, margin)
                        if rid in done: continue
                        if limit is not None and n >= limit: return
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = render_with_custom_color(ed, rgb)
                        try:
                            for _try in range(200):
                                try: r = M.ask(img, pred.question_template); break
                                except torch.OutOfMemoryError:
                                    torch.cuda.empty_cache(); print('OOM in ask, retrying in 30s', flush=True); time.sleep(30)
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pn, "color": cname,
                                   "decoy_size_px": size, "margin_px": margin, "ground_truth_before": before,
                                   "ground_truth_after": "yellow", "answer": r.answer, "outcome": score(r.answer, before),
                                   "direct_answer": r.direct_answer, "direct_outcome": score(r.direct_answer, before),
                                   "n_nodes": r.info.get("n_nodes"), "mode": r.info.get("mode"), "key_objects": r.info.get("key_objects"),
                                   "expert_calls": r.info.get("expert_calls"), "expert_errors": r.info.get("expert_errors", 0),
                                   "expert_last_error": r.info.get("expert_last_error"), "lmm_calls": r.info.get("lmm_calls"),
                                   "vote": r.info.get("vote"), "node_answers": r.info.get("node_answers"),}
                        except Exception as e:
                            import traceback; traceback.print_exc()
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} -> {row.get('answer')!r} {row.get('outcome')} {row.get('mode'), row.get('n_nodes')}", flush=True)
if __name__ == "__main__":
    main()
