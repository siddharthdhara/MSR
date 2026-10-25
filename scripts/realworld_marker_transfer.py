"""Real-image marker-transfer study, multiple datasets (V*Bench, TreeBench, COCO-SmallColor; see scripts/realworld_datasets.py).
Conditions on the target box(es) (marker colour (255,0,255); line width round(2*L/512), pad/arrow sizes relative to long side L as in
scripts/vstarbench_marker_transfer.py):
  NONE          clean image, original question
  SENT_ONLY     clean image, marker sentence added to the question text, nothing drawn
  BOX_ON        outline on the box edge (+ marker sentence)
  BOX_PAD       outline at gap round(6*L/512) (+ sentence)
  BOX_TOKENGAP  outline at gap round(32*L/512) (~2 vision-token cells) (+ sentence)
  ARROW         non-overlapping pointer above (below if no room) the box centre (+ sentence)
  TEXT_COORD    nothing drawn; 'The target object is located at pixel box (x1,y1,x2,y2).' in coordinates of the image fed to the model
  DUAL_VIEW     two images (clean, then BOX_ON-marked) via vlm_zoo.ask_multi + 'The second image is the same scene with the target object marked with a magenta box.'
  CROP          oracle crop (union box + 0.5*max(w,h,60) context on each side)
Several target boxes: all are marked/listed; text uses the plural ('objects', 'boxes') -- the singular sentence is used for one box.
Image is resized (LANCZOS) to long side LONG[dataset] px (V*Bench/TreeBench 1792 as in the V* pilot, COCO 1024); boxes scaled. Marker boxes are NOT
clamped to the image (parts outside the canvas are simply not drawn, as in the V* pilot). Greedy, max_new_tokens=8, resumable JSONL (row_id dedupe).
Output: results/raw/realworld/<dataset>/<model>.jsonl. target_area_frac = UNION area of target boxes / image area (resized frame, clipped to image);
target_min_side_px = min over boxes of min(w,h) in the resized frame; image_long_side = long side of the resized full image."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from realworld_datasets import LOADERS, RAW
MARK = (255, 0, 255); LONG = {"vstarbench": 1792, "treebench": 1792, "coco_smallcolor": 1024}
CONDS = ["NONE", "SENT_ONLY", "BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW", "TEXT_COORD", "DUAL_VIEW", "CROP"]
TAIL = "Answer with the option's letter from the given choices directly."

def draw(img, bbs, kind):
    L = max(img.size); w = max(2, round(L * 2 / 512)); m = img.copy(); d = ImageDraw.Draw(m)
    for x1, y1, x2, y2 in bbs:
        if kind == "BOX_ON": d.rectangle([x1, y1, x2, y2], outline=MARK, width=w)
        elif kind in ("BOX_PAD", "BOX_TOKENGAP"):
            p = round(L * (6 if kind == "BOX_PAD" else 32) / 512); d.rectangle([x1 - p, y1 - p, x2 + p, y2 + p], outline=MARK, width=w)
        elif kind == "ARROW":
            s = round(L * 12 / 512); cx = (x1 + x2) / 2; tip = y1 - round(L * 10 / 512)
            if tip < s * 2: tip = y2 + round(L * 10 / 512); d.line([(cx, tip + 2 * s), (cx, tip)], fill=MARK, width=w); d.polygon([(cx - s / 2, tip + s), (cx + s / 2, tip + s), (cx, tip)], fill=MARK)
            else: d.line([(cx, tip - 2 * s), (cx, tip)], fill=MARK, width=w); d.polygon([(cx - s / 2, tip - s), (cx + s / 2, tip - s), (cx, tip)], fill=MARK)
    return m

def build_text(it, extra=""):
    """question text; `extra` (a sentence) goes right after the stem, before the options."""
    ex = (" " + extra) if extra else ""
    if it["full_text"] is not None:
        return it["full_text"].replace("\n(A)", ex + "\n(A)", 1) if extra else it["full_text"]
    return it["stem"] + ex + "\n" + "\n".join(f"({'ABCDEFGHIJK'[i]}) {o}" for i, o in enumerate(it["options"])) + "\n" + TAIL

def union_frac(bbs, W, H):
    m = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in bbs: m[max(0, int(np.floor(y1))):min(H, int(np.ceil(y2))), max(0, int(np.floor(x1))):min(W, int(np.ceil(x2)))] = True
    return float(m.mean())

def run_model(model, datasets, limit, conds, outroot, dump=None):
    from ads.models import vlm_zoo as Z
    Z.load(model)
    def ask(fn, *a):
        for t in range(40):
            try: return fn(*a, max_new_tokens=8).strip()
            except Exception as e:  # CUDA OOM -> wait and retry (shared GPU)
                if "out of memory" not in str(e).lower(): raise
                import torch, gc; gc.collect(); torch.cuda.empty_cache(); print("OOM, retry", t, flush=True); time.sleep(60)
        raise RuntimeError("persistent OOM")
    for ds in datasets:
        items = LOADERS[ds](); items = items[:limit] if limit else items
        out = outroot / ds / f"{model}.jsonl"; out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["row_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
        with out.open("a") as f:
            for n, it in enumerate(items):
                todo = [c for c in conds if f"{ds}:{it['qid']}#{c}" not in done]
                if todo:
                    im0 = it["get_image"](); s = LONG[ds] / max(im0.size)
                    im = im0.resize((round(im0.width * s), round(im0.height * s)), Image.LANCZOS)
                    sx, sy = im.width / im0.width, im.height / im0.height
                    bbs = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in it["boxes"]]
                    area = union_frac(bbs, im.width, im.height); mins = min(min(b[2] - b[0], b[3] - b[1]) for b in bbs); multi = len(bbs) > 1
                    obj = "objects are marked with a magenta marker" if multi else "object is marked with a magenta marker"
                    sent = f"The target {obj}."
                    coords = ", ".join("(%d,%d,%d,%d)" % tuple(round(v) for v in b) for b in bbs)
                    tc = f"The target objects are located at pixel boxes {coords}." if multi else f"The target object is located at pixel box {coords}."
                    dv = "The second image is the same scene with the target objects marked with a magenta box." if multi else "The second image is the same scene with the target object marked with a magenta box."
                for cond in todo:
                    rid = f"{ds}:{it['qid']}#{cond}"
                    if cond == "NONE": ans = ask(Z.ask, im, build_text(it))
                    elif cond == "SENT_ONLY": ans = ask(Z.ask, im, build_text(it, sent))
                    elif cond == "TEXT_COORD": ans = ask(Z.ask, im, build_text(it, tc))
                    elif cond == "DUAL_VIEW": ans = ask(Z.ask_multi, [im, draw(im, bbs, "BOX_ON")], build_text(it, dv))
                    elif cond == "CROP":
                        x1 = min(b[0] for b in bbs); y1 = min(b[1] for b in bbs); x2 = max(b[2] for b in bbs); y2 = max(b[3] for b in bbs)
                        pad = 0.5 * max(x2 - x1, y2 - y1, 60); img = im.crop((max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad)))
                        ans = ask(Z.ask, img, build_text(it))
                    else:
                        img = draw(im, bbs, cond)
                        if dump and n < dump: img.save(f"{dump_dir}/{ds}_{it['qid']}_{cond}.png")
                        ans = ask(Z.ask, img, build_text(it, sent))
                    a = ans.upper().lstrip("( "); pred = a[:1] if a[:1] and a[:1] in it["letters"] else "?"
                    f.write(json.dumps(dict(row_id=rid, model=model, dataset=ds, qid=it["qid"], category=it["category"], condition=cond, answer=ans, pred=pred, label=it["label"],
                                            correct=int(pred == it["label"]), target_area_frac=area, target_min_side_px=mins, image_long_side=max(im.size), n_boxes=len(bbs))) + "\n"); f.flush()
                print(model, ds, n, it["qid"], flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--datasets", default="vstarbench,treebench,coco_smallcolor")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--conds", default=",".join(CONDS)); ap.add_argument("--out", default=str(RAW))
    ap.add_argument("--dump", type=int, default=0, help="save marked PNGs of first N questions to --dump-dir"); ap.add_argument("--dump-dir", default=".")
    a = ap.parse_args(); dump_dir = a.dump_dir
    run_model(a.model, a.datasets.split(","), a.limit, a.conds.split(","), Path(a.out), a.dump)
