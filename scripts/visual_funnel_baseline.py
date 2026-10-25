"""Visual Funnel (CVPR 2026 Findings) on Qwen2.5-VL-3B-Instruct, same 208 CHANGED_UNIQUE cases; also records the repo's own "original" (single-image) answer under the same 256-token cap, as a matched direct baseline. Run with .venv_as (transformers 4.57.1). Resumable JSONL."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene, LAYOUTS
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models import visual_funnel_runner as Q
COLORS = {"yellow_high_contrast": (220, 190, 30), "near_background_low_contrast": (225, 225, 220)}
SIZES, MARGINS = [2, 8], [15, 60]
def rcc(scene, rgb):
    img = Image.new("RGB", (scene.width, scene.height), BACKGROUND_RGB); d = ImageDraw.Draw(img)
    for o in sorted(scene.objects, key=lambda o: o.z_order):
        c = rgb if o is scene.objects[-1] else COLOR_RGB[o.color]; bb = o.bbox()
        if o.shape == "circle": d.ellipse(bb, fill=c)
        elif o.shape == "square": d.rectangle(bb, fill=c)
        else: x0, y0, x1, y1 = bb; d.polygon([(o.cx, y0), (x1, y1), (x0, y1)], fill=c)
    return img
def combos():
    for ln in LAYOUTS:
        sc = make_layout_scene(ln, seed=0)
        for pn, p in PREDICATES.items():
            b = p.unique_object(sc)
            if b is not None: yield ln, pn, b.color
def score(a, before):
    a = a.lower(); return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "visual_funnel_baseline.jsonl"
def main():
    done = set()
    if OUT.exists(): done = {json.loads(l)["row_id"] for l in OUT.read_text().splitlines() if l.strip()}
    n = 0
    with OUT.open("a") as f:
        for layout, pn, before in combos():
            pred = PREDICATES[pn]
            for size in SIZES:
                for margin in MARGINS:
                    scene = make_layout_scene(layout, seed=0); cx, cy = decoy_position_for_predicate(pn, scene, margin=margin)
                    for cname, rgb in COLORS.items():
                        rid = f"{layout}|{pn}|{cname}|{size}|{margin}"
                        if rid in done: continue
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = rcc(ed, rgb)
                        try:
                            r = Q.ask(img, pred.question_template); a_on, a_off = r["visual_funnel_answer"], r["original_answer"]
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pn, "color": cname, "decoy_size_px": size,
                                   "margin_px": margin, "ground_truth_before": before, "ground_truth_after": "yellow",
                                   "answer_vf": a_on, "outcome_vf": score(a_on, before), "answer_original": a_off, "outcome_original": score(a_off, before), "focal_bbox": r["focal_bbox"]}
                        except Exception as e:
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} vf={row.get('outcome_vf')} original={row.get('outcome_original')}", flush=True)
if __name__ == "__main__": main()
