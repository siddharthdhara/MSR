"""DeepEyesV2 (arXiv 2511.05271, Apache-2.0) on the same 208 CHANGED_UNIQUE cases. Run with .venv_deepeyesv2 (py3.11, torch cu128,
transformers 4.57.1). Backbone Qwen2.5-VL-7B-based RL agent (honglyhly/DeepEyesV2_7B_1031), not the 3B model of the main experiments. Resumable JSONL."""
from __future__ import annotations
import json, sys, time
import torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
# local copy of the render helper (scripts.batch_ambiguity_sweep imports the Qwen runner, which needs transformers>=4.5x)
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
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "deepeyesv2_baseline.jsonl"

def main():
    from ads.models import deepeyesv2_runner as V
    V.load(); done = set()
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
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = render_with_custom_color(ed, rgb)
                        try:
                            r = None
                            for attempt in range(6):  # GPU is shared: retry CUDA OOM
                                try: r = V.ask(img, pred.question_template); break
                                except (torch.cuda.OutOfMemoryError, RuntimeError) as oom:
                                    if not any(k in str(oom) for k in ("out of memory", "CUBLAS", "CUDA")): raise
                                    torch.cuda.empty_cache(); time.sleep(60)
                            if r is None: raise RuntimeError("CUDA OOM after 6 retries")
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pn, "color": cname,
                                   "decoy_size_px": size, "margin_px": margin, "ground_truth_before": before,
                                   "ground_truth_after": "yellow", "answer": r.answer, "outcome": score(r.answer, before),
                                   "direct_answer": r.direct_answer, "direct_outcome": score(r.direct_answer, before),
                                   "n_turns": r.n_turns, "n_code_calls": r.n_code_calls, "n_search_calls": r.n_search_calls,
                                   "n_images_returned": r.n_images_returned, "status_note": r.status_note,
                                   "codes": [c[:1500] for c in r.codes], "transcript": r.transcript[:6000]}
                        except Exception as e:
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} -> {row.get('outcome')} (direct {row.get('direct_outcome')}) code={row.get('n_code_calls')} {row.get('error','')}", flush=True)
if __name__ == "__main__":
    main()
