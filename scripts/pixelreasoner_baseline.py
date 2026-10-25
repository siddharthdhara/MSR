"""Pixel Reasoner (NeurIPS 2025, TIGER-Lab/PixelReasoner-RL-v1) on the same 208 CHANGED_UNIQUE cases. Run with .venv_pixelreasoner
(Python 3.11, torch 2.7.1+cu128). Qwen2.5-VL-7B-based, RL-trained crop-zoom tool use. Resumable JSONL.
Matched control from the same checkpoint: `direct_answer` = same model with tools removed from the prompt (official `notool` prompt)."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models import pixelreasoner_runner as V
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
    a = a.lower(); return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / ("pixelreasoner_smoke.jsonl" if LIMIT else "pixelreasoner_baseline.jsonl")

def main():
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
                        if LIMIT and n >= LIMIT: return
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = render_with_custom_color(ed, rgb)
                        try:
                            r = V.ask(img, pred.question_template)
                            d = V.ask(img, pred.question_template, with_tools=False)
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pn, "color": cname,
                                   "decoy_size_px": size, "margin_px": margin, "ground_truth_before": before,
                                   "ground_truth_after": "yellow", "answer": r.answer, "outcome": score(r.answer, before),
                                   "n_tool_calls": r.n_tool_calls, "n_tool_errors": r.n_tool_errors, "bboxes": r.bboxes,
                                   "crop_sizes": r.crop_sizes, "final_text": r.final_text,
                                   "direct_answer": d.answer, "direct_outcome": score(d.answer, before)}
                            if LIMIT: row["transcript"] = r.transcript
                        except __import__('torch').OutOfMemoryError: raise   # GPU is shared: let the retry wrapper resume instead of logging a fake ERROR row
                        except Exception as e:
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} -> {row.get('outcome')} tools={row.get('n_tool_calls')} direct={row.get('direct_outcome')}", flush=True)
if __name__ == "__main__":
    main()
