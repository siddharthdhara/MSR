"""Real-image test of the size law: the SAME marker geometry in absolute pixels (line width 2 px, pad 6 px, arrow 12 px, as in the synthetic study)
applied to real-image targets at several input resolutions, so the target's size in pixels (and vision-token cells) is varied while the marker is fixed.
Datasets: V*Bench / TreeBench / COCO-SmallColor via scripts/realworld_datasets.py. Resolutions (long side): V*/Tree {1792,1024,512,256}, COCO {1024,512,256}.
Conditions: NONE, BOX_ON (2px outline on the box edge), BOX_PAD6 (2px outline, 6px gap), ARROW (fixed 12px pointer 10px above), TEXT_COORD. Output:
results/raw/realworld_fixedpx/<dataset>/<model>.jsonl (row_id = ds:qid@S#cond)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from realworld_datasets import LOADERS
from realworld_marker_transfer import build_text, MARK
OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "realworld_fixedpx"
RES = {"vstarbench": [1792, 1024, 512, 256], "treebench": [1792, 1024, 512, 256], "coco_smallcolor": [1024, 512, 256]}
CONDS = ["NONE", "BOX_ON", "BOX_PAD6", "ARROW", "TEXT_COORD"]

def draw(img, bbs, kind):
    m = img.copy(); d = ImageDraw.Draw(m)
    for x1, y1, x2, y2 in bbs:
        if kind == "BOX_ON": d.rectangle([x1, y1, x2, y2], outline=MARK, width=2)
        elif kind == "BOX_PAD6": d.rectangle([x1 - 6, y1 - 6, x2 + 6, y2 + 6], outline=MARK, width=2)
        elif kind == "ARROW":
            cx = (x1 + x2) / 2; tip = y1 - 10
            if tip < 24: tip = y2 + 10; d.line([(cx, tip + 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip + 6), (cx + 4, tip + 6), (cx, tip)], fill=MARK)
            else: d.line([(cx, tip - 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip - 6), (cx + 4, tip - 6), (cx, tip)], fill=MARK)
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--datasets", default="vstarbench,treebench,coco_smallcolor"); a = ap.parse_args()
    from ads.models import vlm_zoo as Z
    Z.load(a.model)
    def ask(fn, *x):
        for t in range(40):
            try: return fn(*x, max_new_tokens=8).strip()
            except Exception as e:
                if "out of memory" not in str(e).lower(): raise
                import torch, gc; gc.collect(); torch.cuda.empty_cache(); time.sleep(60)
        raise RuntimeError("persistent OOM")
    for ds in a.datasets.split(","):
        items = LOADERS[ds](); out = OUT / ds / f"{a.model}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["row_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
        with out.open("a") as f:
            for n, it in enumerate(items):
                im0 = it["get_image"]()
                for S in RES[ds]:
                    todo = [c for c in CONDS if f"{ds}:{it['qid']}@{S}#{c}" not in done]
                    if not todo: continue
                    s = S / max(im0.size); im = im0.resize((max(1, round(im0.width * s)), max(1, round(im0.height * s))), Image.LANCZOS)
                    bbs = [[b[0] * s, b[1] * s, b[2] * s, b[3] * s] for b in it["boxes"]]; mins = min(min(b[2] - b[0], b[3] - b[1]) for b in bbs); multi = len(bbs) > 1
                    sent = "The target objects are marked with a magenta marker." if multi else "The target object is marked with a magenta marker."
                    coords = ", ".join("(%d,%d,%d,%d)" % tuple(round(v) for v in b) for b in bbs)
                    tc = f"The target objects are located at pixel boxes {coords}." if multi else f"The target object is located at pixel box {coords}."
                    for c in todo:
                        txt = build_text(it) if c == "NONE" else (build_text(it, tc) if c == "TEXT_COORD" else build_text(it, sent))
                        ans = ask(Z.ask, im if c in ("NONE", "TEXT_COORD") else draw(im, bbs, c), txt)
                        x = ans.upper().lstrip("( "); pred = x[:1] if x[:1] and x[:1] in it["letters"] else "?"
                        f.write(json.dumps(dict(row_id=f"{ds}:{it['qid']}@{S}#{c}", model=a.model, dataset=ds, qid=it["qid"], res=S, condition=c, answer=ans, pred=pred, label=it["label"], correct=int(pred == it["label"]), target_min_side_px=mins, n_boxes=len(bbs))) + "\n"); f.flush()
                if n % 20 == 0: print(a.model, ds, n, flush=True)

if __name__ == "__main__": main()
