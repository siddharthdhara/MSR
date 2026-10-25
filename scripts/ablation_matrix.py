"""Ablation matrix (TASK_LIST sec. 9) for the pivoted claim, run per VLM via ads/models/vlm_zoo.py.
Usage: python scripts/ablation_matrix.py --model qwen25vl_3b --only A03,A04 ; rows -> results/raw/ablations/<A>_<model>.jsonl (resumable).
Items that need a proposed acquisition method (A09-A10 crop stride, A12, A14, A20) are NOT implemented here (see reports/ablation_matrix.md)."""
from __future__ import annotations
import argparse, io, json, random, re, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.scene_graph.generator import insert_decoy, COLOR_RGB, BACKGROUND_RGB, SceneObject
from ads.scene_graph.layouts import make_layout_scene, LAYOUTS
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate
from ads.scene_graph.render_variants import render_v
from scripts.marker_study import cases, box, arrow, MARK

OUT = Path(__file__).resolve().parents[1] / "results" / "raw" / "ablations"; OUT.mkdir(parents=True, exist_ok=True)
CW = ["yellow", "red", "green", "blue", "orange", "purple"]
NUMW = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}

def color_score(ans, truth, alt):
    a = ans.lower()
    if truth in a and alt not in a: return "CORRECT"
    if alt in a and truth not in a: return "STALE"
    return "OTHER"

def last_color(ans):
    hits = [(m.start(), m.group()) for w in CW for m in re.finditer(w, ans.lower())]
    return max(hits)[1] if hits else ""

def count_score(ans, truth):
    m = re.search(r"\d+", ans); v = int(m.group()) if m else next((n for w, n in NUMW.items() if w in ans.lower()), None)
    return "CORRECT" if v == truth else "OTHER"

def yn_score(ans, truth):
    a = ans.lower().strip(); v = "yes" if a.startswith("yes") else ("no" if a.startswith("no") else "?")
    return "CORRECT" if v == truth else "OTHER"

class Writer:
    def __init__(self, abl, model):
        self.p = OUT / f"{abl}_{model}.jsonl"; self.abl = abl; self.model = model
        self.done = {json.loads(l)["row_id"] for l in self.p.read_text().splitlines() if l.strip()} if self.p.exists() else set()
        self.f = self.p.open("a")
    def skip(self, rid): return rid in self.done
    def write(self, rid, **kw):
        self.f.write(json.dumps({"row_id": rid, "ablation": self.abl, "model": self.model, **kw}, default=str) + "\n"); self.f.flush()

def ask_timed(Z, img, q, **kw):
    t = time.time(); a = Z.ask(img, q, **kw); return a, round(time.time() - t, 3), Z.last_ntok()

def HC(): return [c for c in cases() if c["cname"] == "yellow_high_contrast"]

def resize(img, s, kernel):
    K = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS, "box": Image.BOX}[kernel]
    n = int(round(img.width * s)); return img.resize((n, n), K)

def jpeg(img, q):
    b = io.BytesIO(); img.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")

def quant(img, bits):
    a = np.array(img); sh = 8 - bits; return Image.fromarray(((a >> sh) << sh).astype(np.uint8))

def A03(Z, W):  # resize kernel, JPEG, colour quantisation (NONE condition, all 208 cases)
    V = [("native", lambda im: im)] + [(f"{k}_x{s}", (lambda im, k=k, s=s: resize(im, s, k))) for s in (0.5, 0.25) for k in ("nearest", "bilinear", "bicubic", "lanczos", "box")] \
        + [(f"jpeg{q}", (lambda im, q=q: jpeg(im, q))) for q in (90, 50, 20)] + [(f"quant{b}bit", (lambda im, b=b: quant(im, b))) for b in (6, 4, 3)]
    for c in cases():
        img = render_v(c["scene"], c["rgb"])
        for name, fn in V:
            rid = f"{c['rid']}#{name}"
            if W.skip(rid): continue
            a, t, n = ask_timed(Z, fn(img), c["question"]); W.write(rid, variant=name, case=c["rid"], color=c["cname"], size=c["size"], answer=a, outcome=color_score(a, "yellow", c["before"]), latency=t, ntok=n)

def A04(Z, W):  # position of decoy relative to the 28px token grid: cross-axis shifts
    for c in cases():
        pn = c["pred"]; sc0 = make_layout_scene(c["layout"], seed=0); cx0, cy0 = decoy_position_for_predicate(pn, sc0, margin=c["margin"])
        for d in (0, 4, 8, 12, 16, 20, 24):
            cx, cy = (cx0, cy0 + d) if pn in ("leftmost", "rightmost") else (cx0 + d, cy0)
            rid = f"{c['rid']}#shift{d}"
            if W.skip(rid): continue
            ed = insert_decoy(sc0, shape="circle", color="yellow", cx=cx, cy=cy, size=c["size"], new_scene_id=rid)
            if PREDICATES[pn].unique_object(ed) is not ed.objects[-1]: continue
            a, t, n = ask_timed(Z, render_v(ed, c["rgb"]), c["question"])
            ph = ((cx if pn in ("topmost", "bottommost") else cy) * 504 / 512) % 28
            W.write(rid, variant=f"shift{d}", case=c["rid"], color=c["cname"], size=c["size"], shift=d, grid_phase_px=round(ph, 2), answer=a, outcome=color_score(a, "yellow", c["before"]))

def A05_A23(Z, W):  # decoy contrast x size, anti-aliasing, textured background (yellow only, margins 15/60)
    for c in HC():
        for alpha in (0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
            for size in (1, 2, 3, 4, 6, 8):
                for aa in (1, 4):
                    rid = f"{c['rid']}#a{alpha}_s{size}_aa{aa}"
                    if W.skip(rid): continue
                    sc0 = make_layout_scene(c["layout"], seed=0); cx, cy = decoy_position_for_predicate(c["pred"], sc0, margin=c["margin"])
                    ed = insert_decoy(sc0, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                    img = render_v(ed, COLOR_RGB["yellow"], alpha=alpha, aa=aa)
                    a, t, n = ask_timed(Z, img, c["question"])
                    W.write(rid, variant="contrast_size_aa", alpha=alpha, size=size, aa=aa, case=c["rid"], layout=c["layout"], predicate=c["pred"], margin=c["margin"], answer=a, outcome=color_score(a, "yellow", c["before"]))
        for seed in (0, 1):
            for size in (2, 8):
                rid = f"{c['rid']}#tex{seed}_s{size}"
                if W.skip(rid): continue
                sc0 = make_layout_scene(c["layout"], seed=0); cx, cy = decoy_position_for_predicate(c["pred"], sc0, margin=c["margin"])
                ed = insert_decoy(sc0, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                a, t, n = ask_timed(Z, render_v(ed, COLOR_RGB["yellow"], texture_seed=hash(c["rid"]) % 1000 + seed), c["question"])
                W.write(rid, variant="texture", texture_seed=seed, size=size, case=c["rid"], answer=a, outcome=color_score(a, "yellow", c["before"]))

def A06_A15(Z, W):  # number/consistency of decoys + transitions (clean / unchanged / changed / same-answer tie / conflicting tie)
    ORANGE = (230, 120, 20)
    for c in HC():
        pn, sc0 = c["pred"], make_layout_scene(c["layout"], seed=0); cx, cy = decoy_position_for_predicate(pn, sc0, margin=c["margin"]); before = c["before"]
        axis_x = pn in ("leftmost", "rightmost"); sgn = -1 if pn in ("leftmost", "topmost") else 1
        def pos(back, cross): return (cx - sgn * back, cy + cross) if axis_x else (cx + cross, cy - sgn * back)
        def mk(extra_specs, rid):  # extra_specs: [(back,cross,rgb)] extra decoys (yellow lead decoy always present unless None)
            ed = insert_decoy(sc0, shape="circle", color="yellow", cx=cx, cy=cy, size=c["size"], new_scene_id=rid)
            extra = []
            for back, cross, rgb in extra_specs:
                x, y = pos(back, cross); extra.append((SceneObject("e", "circle", "red", int(x), int(y), c["size"], 99), rgb))
            return ed, extra
        V = {"clean": (None, before, "yellow"), "n1": ([], "yellow", before)}
        for n in (2, 4):
            V[f"n{n}_same"] = ([(10 * k, 60 * k * (-1) ** k, (220, 190, 30)) for k in range(1, n)], "yellow", before)
            V[f"n{n}_conflict"] = ([(10 * k, 60 * k * (-1) ** k, ORANGE) for k in range(1, n)], "yellow", before)
        V["tie_same_answer"] = ([(0, 80, (220, 190, 30))], "yellow", before)        # two yellow at identical extreme coordinate
        V["tie_conflict"] = ([(0, 80, ORANGE)], "AMBIG", before)                      # yellow vs orange at identical extreme coordinate
        sc_in = None
        for name, (spec, truth, alt) in V.items():
            rid = f"{c['rid']}#{name}"
            if W.skip(rid): continue
            if spec is None: img = render_v(sc0, c["rgb"]); sc_use = sc0
            else:
                ed, extra = mk(spec, rid); img = render_v(ed, c["rgb"], extra=extra)
            a, t, n_ = ask_timed(Z, img, c["question"])
            if truth == "AMBIG":
                al = a.lower(); oc = "BOTH_MENTIONED" if ("yellow" in al and "orange" in al) else ("YELLOW_ONLY" if "yellow" in al else ("ORANGE_ONLY" if "orange" in al else ("STALE" if before in al else "OTHER")))
            else: oc = color_score(a, truth, alt)
            W.write(rid, variant=name, case=c["rid"], layout=c["layout"], predicate=pn, size=c["size"], margin=c["margin"], answer=a, outcome=oc)
        # UNCHANGED_UNIQUE: yellow decoy placed inside the scene (not extreme): truth stays `before`
        rid = f"{c['rid']}#unchanged"
        if not W.skip(rid):
            tries = [(256, 256), (200, 300), (300, 200), (256, 180), (180, 256)]
            for (x, y) in tries:
                ed = insert_decoy(sc0, shape="circle", color="yellow", cx=x, cy=y, size=c["size"], new_scene_id=rid)
                if PREDICATES[pn].unique_object(ed) is sc0 and False: pass
                b = PREDICATES[pn].unique_object(ed)
                if b is not None and b is not ed.objects[-1] and b.color == before: break
            else: continue
            a, t, n_ = ask_timed(Z, render_v(ed, c["rgb"]), c["question"])
            W.write(rid, variant="unchanged", case=c["rid"], layout=c["layout"], predicate=pn, size=c["size"], margin=c["margin"], answer=a, outcome=color_score(a, before, "yellow"))

def A07(Z, W):  # input resolution (upscaling / downscaling)
    for c in cases():
        img = render_v(c["scene"], c["rgb"])
        for s in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            rid = f"{c['rid']}#x{s}"
            if W.skip(rid): continue
            a, t, n = ask_timed(Z, resize(img, s, "bicubic"), c["question"])
            W.write(rid, variant=f"x{s}", scale=s, case=c["rid"], color=c["cname"], size=c["size"], answer=a, outcome=color_score(a, "yellow", c["before"]), latency=t, ntok=n)

def tiles(img, g):
    w = img.width // g; return [img.crop((j * w, i * w, (j + 1) * w, (i + 1) * w)) for i in range(g) for j in range(g)]

def A08(Z, W):  # view budget: global image + k tiles (uniform full grids, random subsets of 4x4 grid, oracle tile)
    pre = "The first image is the full scene; the remaining images are zoomed crops of parts of it. "
    for c in HC():
        img = render_v(c["scene"], c["rgb"]); dec = c["scene"].objects[-1]; g4 = tiles(img, 4)
        oi = int(dec.cy // 128) * 4 + int(dec.cx // 128)
        specs = [("global_only", [])] + [(f"uniform_g{g}", tiles(img, g)) for g in (2, 3, 4)] + [("oracle_tile_g4", [g4[oi]])]
        for b in (1, 2, 4, 8):
            for seed in range(3):
                idx = random.Random(f"{c['rid']}{seed}{b}").sample(range(16), b); specs.append((f"random{b}_s{seed}", [g4[i] for i in idx]))
        for name, views in specs:
            rid = f"{c['rid']}#{name}"
            if W.skip(rid): continue
            t = time.time(); a = Z.ask_multi([img] + views, (pre if views else "") + c["question"]) if views else Z.ask(img, c["question"]); lat = round(time.time() - t, 3)
            W.write(rid, variant=name, n_views=len(views), case=c["rid"], size=c["size"], margin=c["margin"], answer=a, outcome=color_score(a, "yellow", c["before"]), latency=lat, ntok=Z.last_ntok())

def A13_A24(Z, W):  # confidence / risk-coverage (first-token max prob) for NONE, overlapping box, arrow
    for c in cases():
        img = render_v(c["scene"], c["rgb"]); dec = c["scene"].objects[-1].bbox(); one = " I have marked 1 object with a magenta marker."
        for name, im, q in [("NONE", img, c["question"]), ("BOX", box(img, dec, 6), c["question"] + one), ("ARROW", arrow(img, dec), c["question"] + one)]:
            rid = f"{c['rid']}#{name}"
            if W.skip(rid): continue
            a, conf, n = Z.ask_conf(im, q)
            W.write(rid, variant=name, case=c["rid"], color=c["cname"], size=c["size"], margin=c["margin"], answer=a, conf=conf, outcome=color_score(a, "yellow", c["before"]))

def A17(Z, W):  # prompt style: constrained / free-form / CoT, x {NONE, BOX, ARROW}
    P = {"constrained": lambda q: q, "freeform": lambda q: q.replace(" Answer with a single color word.", ""),
         "cot": lambda q: q.replace(" Answer with a single color word.", "") + " Think step by step, then end with 'Answer: <color>'."}
    for c in cases():
        img = render_v(c["scene"], c["rgb"]); dec = c["scene"].objects[-1].bbox(); one = " I have marked 1 object with a magenta marker."
        for cond, im, suf in [("NONE", img, ""), ("BOX", box(img, dec, 6), one), ("ARROW", arrow(img, dec), one)]:
            for pn, fn in P.items():
                rid = f"{c['rid']}#{cond}#{pn}"
                if W.skip(rid): continue
                a = Z.ask(im, fn(c["question"]) + suf, max_new_tokens=256 if pn == "cot" else 48)
                W.write(rid, variant=f"{cond}/{pn}", cond=cond, prompt=pn, case=c["rid"], color=c["cname"], answer=a, outcome=color_score(last_color(a) or a, "yellow", c["before"]))

def A22(Z, W):  # question types
    for c in cases():
        img = render_v(c["scene"], c["rgb"]); clean = render_v(make_layout_scene(c["layout"], seed=0), c["rgb"])
        Q = [("count", img, "How many objects are in this image? Answer with a number.", lambda a: count_score(a, 4)), ("count_clean", clean, "How many objects are in this image? Answer with a number.", lambda a: count_score(a, 3)),
             ("exist_yellow", img, "Is there a yellow object in this image? Answer yes or no.", lambda a: yn_score(a, "yes")), ("exist_yellow_clean", clean, "Is there a yellow object in this image? Answer yes or no.", lambda a: yn_score(a, "no")),
             ("negation", img, "Which object is not red, blue or green? Answer with its color.", lambda a: color_score(a, "yellow", c["before"]))]
        for name, im, q, sc in Q:
            rid = f"{c['rid']}#{name}"
            if W.skip(rid): continue
            a = Z.ask(im, q); W.write(rid, variant=name, case=c["rid"], color=c["cname"], size=c["size"], answer=a, outcome=sc(a))

ABL = {"A03": A03, "A04": A04, "A05_A23": A05_A23, "A06_A15": A06_A15, "A07": A07, "A08": A08, "A13_A24": A13_A24, "A17": A17, "A22": A22}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--only", default=",".join(ABL)); a = ap.parse_args()
    from ads.models import vlm_zoo as Z
    Z.load(a.model)
    for k in a.only.split(","):
        print("==", k, flush=True); ABL[k](Z, Writer(k, a.model))
