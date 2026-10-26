"""ADS-Scale study: N random scenes x marker/mitigation conditions x VLM (clustered inference by scene). Usage: --model KEY [--n 600]
Conditions: NONE, SENT_ONLY, THIN_BOX (outline on edge), BOX6 (6px gap), PAD16, PAD32, ARROW, ALL_BOX_ORACLE (6px boxes on every object), TEXT_COORD, DUAL_VIEW.
Every marker refers to the answer-bearing object (the decoy), i.e. the 'correct detection' set-of-marks case. Rows include marker geometry."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from ads.scene_graph.generator import COLOR_RGB
from scripts.marker_study import box, arrow, score
from ads.marker_safe_policy import choose_marker_plan, text_hint_for_bbox
ROOT = Path(__file__).resolve().parents[1]
ONE = " I have marked 1 object with a magenta marker."

def geom(img, marked, dec):
    a, b = np.array(marked), np.array(img); mk = (a == np.array([255, 0, 255])).all(-1) & ~(b == np.array([255, 0, 255])).all(-1)
    if not mk.any(): return {"dmin": None, "co": False, "n_px": 0}
    ys, xs = np.nonzero(mk); x1, y1, x2, y2 = dec.bbox(); d = np.maximum(np.maximum(np.maximum(x1 - xs, xs - x2), 0), np.maximum(np.maximum(y1 - ys, ys - y2), 0)); s = 504 / 512
    cell = (int((x1 + x2) / 2 * s // 28), int((y1 + y2) / 2 * s // 28)); co = bool((((xs * s // 28).astype(int) == cell[0]) & ((ys * s // 28).astype(int) == cell[1])).any())
    return {"dmin": int(d.min()), "co": co, "n_px": int(mk.sum())}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--large-targets", action="store_true"); a = ap.parse_args()
    OUT = ROOT / "results" / "raw" / ("adsscale_large" if a.large_targets else "adsscale")
    OUT.mkdir(parents=True, exist_ok=True)
    from ads.models import vlm_zoo as Z
    Z.load(a.model); p = OUT / f"{a.model}.jsonl"
    done = {json.loads(l)["row_id"] for l in p.read_text().splitlines() if l.strip()} if p.exists() else set()
    with p.open("a") as f:
        for seed in range(a.n):
            c = make(seed, [16, 32, 48, 64, 80] if a.large_targets else None); sc = c["scene"]; dec = sc.objects[-1]; bb = dec.bbox(); q = c["question"]
            img = render_v(sc, COLOR_RGB["yellow"], texture_seed=seed if c["textured"] else None)
            m6 = box(img, bb, 6); allb = img
            for o in sc.objects: allb = box(allb, o.bbox(), 6)
            plan = choose_marker_plan(
                bb,
                image_long_side_px=max(sc.width, sc.height),
                requested_gap_px=32,
            )
            if plan.mode == "BOX":
                safe_im = box(img, bb, plan.gap_px or 0)
                safe_text = q + ONE
            else:
                safe_im = img
                safe_text = text_hint_for_bbox(q, bb)
            conds = {"NONE": (img, q, img), "SENT_ONLY": (img, q + ONE, img), "THIN_BOX": (box(img, bb, 0, 1), q + ONE, None), "BOX6": (m6, q + ONE, None), "PAD16": (box(img, bb, 16), q + ONE, None),
                     "PAD32": (box(img, bb, 32), q + ONE, None), "ARROW": (arrow(img, bb), q + ONE, None), "ALL_BOX_ORACLE": (allb, f"{q} I have marked {len(sc.objects)} objects with magenta markers.", None),
                     "TEXT_COORD": (img, f"{q} The target object is located at pixel box ({bb[0]},{bb[1]},{bb[2]},{bb[3]}).", img),
                     "SAFE_MARKER": (safe_im, safe_text, None),
                     "DUAL_VIEW": ([img, m6], f"The second image is the same scene with the target object marked with a magenta box. {q}", None)}
            for name, (im, text, ref) in conds.items():
                rid = f"{seed}#{name}"
                if rid in done: continue
                t = time.time(); ans = Z.ask_multi(im, text) if isinstance(im, list) else Z.ask(im, text); lat = round(time.time() - t, 3)
                g = {} if name in ("NONE", "SENT_ONLY", "TEXT_COORD", "SAFE_MARKER") else geom(img, (im[1] if isinstance(im, list) else im), dec)
                f.write(json.dumps({"row_id": rid, "model": a.model, "scene": seed, "condition": name, "decoy_size_px": c["size"], "decoy_diam_px": 2 * c["size"], "predicate": c["pred"], "margin_px": c["margin"], "textured": c["textured"],
                                    "n_base": c["n_base"], "paraphrase": seed % 3, "before": c["before"], "answer": ans, "outcome": score(ans, c["before"]), "latency": lat,
                                    "policy_mode": plan.mode if name == "SAFE_MARKER" else None,
                                    "target_cells": plan.target_cells if name == "SAFE_MARKER" else None,
                                    "policy_reason": plan.reason if name == "SAFE_MARKER" else None,
                                    **{f"g_{k}": v for k, v in g.items()}}) + "\n"); f.flush()
            if seed % 25 == 0: print(a.model, seed, flush=True)

if __name__ == "__main__": main()
