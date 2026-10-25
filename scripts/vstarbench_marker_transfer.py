"""A18: does the marker-overlap effect transfer to real images? V*Bench (craigwu/vstar_bench, 191 multiple-choice questions on
high-resolution SA-1B photos with annotated target boxes). Conditions on the TARGET box(es): NONE, BOX_ON (outline on the object boundary),
BOX_PAD (outline at a gap of 1.2% of the long side, like the synthetic pad), ARROW (non-overlapping pointer), CROP (oracle zoom, upper bound).
Images are downscaled to long side LONG px for all conditions (bbox scaled accordingly). Greedy; resumable JSONL."""
from __future__ import annotations
import argparse, json, sys, glob
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "raw" / "vstarbench"; OUT.mkdir(parents=True, exist_ok=True)
D = Path(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--craigwu--vstar_bench/snapshots/*"))[0])
MARK = (255, 0, 255); LONG = 1792

def boxes_for(q):
    meta = json.loads((D / q["image"]).with_suffix(".json").read_text()); return meta["bbox"]

def draw(img, bbs, kind):
    L = max(img.size); w = max(2, round(L * 2 / 512)); m = img.copy(); d = ImageDraw.Draw(m)
    for x, y, bw, bh in bbs:
        x1, y1, x2, y2 = x, y, x + bw, y + bh
        if kind == "BOX_ON": d.rectangle([x1, y1, x2, y2], outline=MARK, width=w)
        elif kind == "BOX_PAD":
            p = round(L * 6 / 512); d.rectangle([x1 - p, y1 - p, x2 + p, y2 + p], outline=MARK, width=w)
        elif kind == "ARROW":
            s = round(L * 12 / 512); cx = (x1 + x2) / 2; tip = y1 - round(L * 10 / 512)
            if tip < s * 2: tip = y2 + round(L * 10 / 512); d.line([(cx, tip + 2 * s), (cx, tip)], fill=MARK, width=w); d.polygon([(cx - s / 2, tip + s), (cx + s / 2, tip + s), (cx, tip)], fill=MARK)
            else: d.line([(cx, tip - 2 * s), (cx, tip)], fill=MARK, width=w); d.polygon([(cx - s / 2, tip - s), (cx + s / 2, tip - s), (cx, tip)], fill=MARK)
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); a = ap.parse_args()
    from ads.models import vlm_zoo as Z
    Z.load(a.model); out = OUT / f"{a.model}.jsonl"
    done = {json.loads(l)["row_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    qs = [json.loads(l) for l in (D / "test_questions.jsonl").read_text().splitlines() if l.strip()]
    with out.open("a") as f:
        for q in qs:
            im = Image.open(D / q["image"]).convert("RGB"); s = LONG / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            bbs = [[v * s for v in b] for b in boxes_for(q)]
            area = sum(b[2] * b[3] for b in bbs) / (im.width * im.height)
            for cond in ("NONE", "BOX_ON", "BOX_PAD", "ARROW", "CROP"):
                rid = f"{q['question_id']}#{cond}"
                if rid in done: continue
                if cond == "NONE": img, text = im, q["text"]
                elif cond == "CROP":
                    x1 = min(b[0] for b in bbs); y1 = min(b[1] for b in bbs); x2 = max(b[0] + b[2] for b in bbs); y2 = max(b[1] + b[3] for b in bbs)
                    pad = 0.5 * max(x2 - x1, y2 - y1, 60); img = im.crop((max(0, x1 - pad), max(0, y1 - pad), min(im.width, x2 + pad), min(im.height, y2 + pad))); text = q["text"]
                else:
                    img = draw(im, bbs, cond); text = q["text"].replace("\n(A)", " The target object is marked with a magenta marker.\n(A)", 1)
                ans = Z.ask(img, text, max_new_tokens=8).strip().upper()
                pred = ans[:1] if ans[:1] in "ABCD" else "?"
                f.write(json.dumps({"row_id": rid, "model": a.model, "qid": q["question_id"], "category": q["category"], "condition": cond, "answer": ans,
                                    "pred": pred, "label": q["label"], "correct": int(pred == q["label"]), "target_area_frac": area}) + "\n"); f.flush()
            print(a.model, q["question_id"], flush=True)

if __name__ == "__main__": main()
