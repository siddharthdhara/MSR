"""ADS-Scale gap extension: do larger box gaps (48/64/96 px, i.e. 1.7-3.4 token cells) recover tiny decoys? Tiny scenes only (decoy half-width 1 or 2: 200 scenes).
Conditions: NONE, BOX6, PAD32, PAD48, PAD64, PAD96, ARROW40 (pointer 40px above), CORNERS64 (four short corner ticks at gap 64 px instead of a closed box).
Output results/raw/adsscale_ext/<model>.jsonl."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from PIL import ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from ads.scene_graph.generator import COLOR_RGB
from scripts.marker_study import box, score, MARK
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "adsscale_ext"; OUT.mkdir(parents=True, exist_ok=True)
ONE = " I have marked 1 object with a magenta marker."

def corners(img, bb, gap, L=14):
    m = img.copy(); d = ImageDraw.Draw(m); x1, y1, x2, y2 = bb[0] - gap, bb[1] - gap, bb[2] + gap, bb[3] + gap
    for (x, y, sx, sy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        d.line([(x, y), (x + sx * L, y)], fill=MARK, width=2); d.line([(x, y), (x, y + sy * L)], fill=MARK, width=2)
    return m

def arrow_far(img, bb, off=40):
    m = img.copy(); d = ImageDraw.Draw(m); cx = (bb[0] + bb[2]) / 2; tip = bb[1] - off
    if tip < 20: tip = bb[3] + off; d.line([(cx, tip + 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip + 6), (cx + 4, tip + 6), (cx, tip)], fill=MARK)
    else: d.line([(cx, tip - 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip - 6), (cx + 4, tip - 6), (cx, tip)], fill=MARK)
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    from ads.models import vlm_zoo as Z
    Z.load(a.model); p = OUT / f"{a.model}.jsonl"
    done = {json.loads(l)["row_id"] for l in p.read_text().splitlines() if l.strip()} if p.exists() else set()
    with p.open("a") as f:
        for seed in range(600):
            c = make(seed)
            if c["size"] > 2: continue
            sc = c["scene"]; bb = sc.objects[-1].bbox(); q = c["question"]; img = render_v(sc, COLOR_RGB["yellow"], texture_seed=seed if c["textured"] else None)
            conds = {"NONE": (img, q), "BOX6": (box(img, bb, 6), q + ONE), "PAD32": (box(img, bb, 32), q + ONE), "PAD48": (box(img, bb, 48), q + ONE), "PAD64": (box(img, bb, 64), q + ONE), "PAD96": (box(img, bb, 96), q + ONE),
                     "ARROW40": (arrow_far(img, bb), q + ONE), "CORNERS64": (corners(img, bb, 64), q + ONE)}
            for name, (im, text) in conds.items():
                rid = f"{seed}#{name}"
                if rid in done: continue
                ans = Z.ask(im, text); f.write(json.dumps({"row_id": rid, "model": a.model, "scene": seed, "condition": name, "decoy_size_px": c["size"], "before": c["before"], "answer": ans, "outcome": score(ans, c["before"])}) + "\n"); f.flush()

if __name__ == "__main__": main()
