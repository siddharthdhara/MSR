"""RAP, Retrieval-Augmented Perception (ICML 2025, no LICENSE file upstream) on the same 208 CHANGED_UNIQUE cases. Run with .venv_rap (Python 3.10,
torch 2.8+cu128, transformers 4.46.3, LLaVA-NeXT `llava` package). Backbone liuhaotian/llava-v1.5-7b + openbmb/VisRAG-Ret retriever, training-free.
direct_answer = same LLaVA-1.5-7B without RAP (no_rag=True). Resumable JSONL.
Usage: .venv_rap/bin/python scripts/rap_baseline.py [--limit N  (smoke test, writes rap_smoke.jsonl)]"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.models import rap_runner as V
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
    a = a.lower(); return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "rap_baseline.jsonl"
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None  # smoke test
if LIMIT is not None: OUT = OUT.with_name("rap_smoke.jsonl")

def ask_retry(img, q, tries=30):
    """The GPU is shared with other jobs; retry (with waiting) only on CUDA OOM, never on other errors."""
    import time, torch
    for i in range(tries):
        try: return V.ask(img, q)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache(); print(f"CUDA OOM (shared GPU), retry {i+1}/{tries}", flush=True); time.sleep(30)
    return V.ask(img, q)

def ask_retry_load(tries=60):
    import time, torch
    for i in range(tries):
        try: return V.load()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower(): raise
            print(f"load OOM (shared GPU), retry {i+1}/{tries}", flush=True); time.sleep(60)
    return V.load()

def main():
    ask_retry_load(); done = set()
    if OUT.exists():  # resume: drop earlier ERROR rows (transient CUDA OOMs on the shared GPU) so they are retried
        keep = [l for l in OUT.read_text().splitlines() if l.strip() and json.loads(l).get("status") != "ERROR"]
        OUT.write_text("".join(l + "\n" for l in keep)); done = {json.loads(l)["row_id"] for l in keep}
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
                        if LIMIT is not None and n >= LIMIT: return
                        ed = insert_decoy(scene, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = pred.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id:
                            f.write(json.dumps({"row_id": rid, "status": "SKIPPED_INVALID_CONSTRUCTION"}) + "\n"); f.flush(); continue
                        img = render_with_custom_color(ed, rgb)
                        try:
                            r = ask_retry(img, pred.question_template)
                            row = {"row_id": rid, "status": "OK", "layout": layout, "predicate": pn, "color": cname,
                                   "decoy_size_px": size, "margin_px": margin, "ground_truth_before": before,
                                   "ground_truth_after": "yellow", "answer": r.answer, "outcome": score(r.answer, before),
                                   "direct_answer": r.direct_answer, "direct_outcome": score(r.direct_answer, before),
                                   "rag_image_size": r.rag_image_size, "n_patches_total": r.n_patches_total, "n_patches_kept": r.n_patches_kept, "kept_patch_ids": r.kept_patch_ids, "steps": r.steps,
                                   }
                        except Exception as e:
                            import traceback; traceback.print_exc()
                            row = {"row_id": rid, "status": "ERROR", "error": f"{type(e).__name__}: {e}"}
                        f.write(json.dumps(row) + "\n"); f.flush(); n += 1
                        print(f"[{n}] {rid} -> {row.get('outcome')} direct={row.get('direct_outcome')} ans={row.get('answer')!r}", flush=True)
if __name__ == "__main__":
    main()
