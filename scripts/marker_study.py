"""Unified marker study (Sec. 7): same 208 CHANGED_UNIQUE cases, every VLM in ads/models/vlm_zoo.py, identical prompts.
Step 1 (--make-dets): cache SAM3 detections once. Step 2 (--model KEY): run all marker conditions, resumable JSONL.
Conditions (decoy = the newly inserted yellow object; 'oracle' boxes come from the scene graph, not from SAM3):
  NONE            plain question
  ALL_BOX         SAM3 detections, numbered padded boxes + 'numbered magenta boxes' sentence (the set-of-marks condition of Sec. 6)
  OTHERS_BOX      oracle padded boxes on the 3 non-decoy objects only
  BOX_LABELED / BOX_UNLABELED / THIN_BOX / ARROW_NEARBY   marker style on the decoy only (oracle bbox)
  ARROW_ALL       non-overlapping arrows on all 4 objects
  TEXT_HINT       no pixels changed; text gives the decoy's approximate pixel coordinates
  SAFE_MARKER     risk-aware policy: safe padded box or coordinate text hint
  SENT_ONLY       marker sentence, no drawn marker (text-only control); SENT_ONLY_ALL: '4 objects' variant
  PADk            unlabeled 2px box at gap k px around the decoy bbox (dose-response, k in PAD_SWEEP)"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import ImageDraw
from ads.marker_safe_policy import choose_marker_plan, text_hint_for_bbox
from ads.scene_graph.generator import insert_decoy
from ads.scene_graph.layouts import make_layout_scene, LAYOUTS
from ads.scene_graph.predicates import PREDICATES, decoy_position_for_predicate

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "results" / "raw" / "marker_study"
DETS = OUTDIR / "sam3_dets.json"
MARK = (255, 0, 255)
COLORS = {"yellow_high_contrast": (220, 190, 30), "near_background_low_contrast": (225, 225, 220)}
SIZES, MARGINS = [2, 8], [15, 60]
PAD_SWEEP = [0, 2, 4, 8, 16, 32]

def render(scene, color_rgb):
    from scripts.batch_ambiguity_sweep import render_with_custom_color
    return render_with_custom_color(scene, color_rgb)

def cases():
    for ln in LAYOUTS:
        sc0 = make_layout_scene(ln, seed=0)
        for pn, p in PREDICATES.items():
            b = p.unique_object(sc0)
            if b is None: continue
            for size in SIZES:
                for margin in MARGINS:
                    cx, cy = decoy_position_for_predicate(pn, sc0, margin=margin)
                    for cname, rgb in COLORS.items():
                        rid = f"{ln}|{pn}|{cname}|{size}|{margin}"
                        ed = insert_decoy(sc0, shape="circle", color="yellow", cx=cx, cy=cy, size=size, new_scene_id=rid)
                        aft = p.unique_object(ed)
                        if aft is None or aft.obj_id != ed.objects[-1].obj_id: continue
                        yield dict(rid=rid, layout=ln, pred=pn, before=b.color, size=size, margin=margin, cname=cname,
                                   rgb=rgb, scene=ed, question=p.question_template)

def box(img, bb, pad, width=2, label=None):
    m = img.copy(); d = ImageDraw.Draw(m); x1, y1, x2, y2 = bb
    d.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=MARK, width=width)
    if label: d.text((x1 - pad, max(0, y1 - pad - 14)), label, fill=MARK)
    return m

def arrow(img, bb):
    m = img.copy(); d = ImageDraw.Draw(m); x1, y1, x2, y2 = bb; cx = (x1 + x2) / 2
    tip = y1 - 10
    if tip < 5:
        tip = y2 + 10; d.line([(cx, tip + 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip + 6), (cx + 4, tip + 6), (cx, tip)], fill=MARK)
    else:
        d.line([(cx, tip - 12), (cx, tip)], fill=MARK, width=2); d.polygon([(cx - 4, tip - 6), (cx + 4, tip - 6), (cx, tip)], fill=MARK)
    return m

def draw_all_numbered(img, bbs):
    m = img.copy(); d = ImageDraw.Draw(m)
    for i, (x1, y1, x2, y2) in enumerate(bbs):
        d.rectangle([x1 - 6, y1 - 6, x2 + 6, y2 + 6], outline=MARK, width=2); d.text((x1 - 6, max(0, y1 - 20)), str(i + 1), fill=MARK)
    return m

def build_conditions(c, img, dets):
    """returns {name: (image, question, meta)}"""
    q = c["question"]; objs = c["scene"].objects; dec = objs[-1].bbox(); others = [o.bbox() for o in objs[:-1]]
    one = " I have marked 1 object with a magenta marker."
    out = {"NONE": (img, q, {})}
    if dets is not None and len(dets):
        out["ALL_BOX"] = (draw_all_numbered(img, dets), f"{q} I have marked {len(dets)} detected object(s) with numbered magenta boxes.", {"n_boxes": len(dets)})
    m = img
    for bb in others: m = box(m, bb, 6)
    out["OTHERS_BOX"] = (m, f"{q} I have marked 3 objects with magenta markers.", {})
    out["BOX_LABELED"] = (box(img, dec, 6, 2, "1"), q + one, {})
    out["BOX_UNLABELED"] = (box(img, dec, 6), q + one, {})
    out["THIN_BOX"] = (box(img, dec, 0, 1), q + one, {})
    out["ARROW_NEARBY"] = (arrow(img, dec), q + one, {})
    m = img
    for bb in others + [dec]: m = arrow(m, bb)
    out["ARROW_ALL"] = (m, f"{q} I have marked 4 objects with magenta markers.", {})
    cx, cy = (dec[0] + dec[2]) / 2, (dec[1] + dec[3]) / 2
    out["TEXT_HINT"] = (img, f"{q} Note: there is a small object near pixel ({cx:.0f}, {cy:.0f}).", {})
    out["SENT_ONLY"] = (img, q + one, {})   # control: the marker sentence without any drawn marker
    out["SENT_ONLY_ALL"] = (img, f"{q} I have marked 4 objects with magenta markers.", {})
    plan = choose_marker_plan(
        dec,
        image_long_side_px=max(c["scene"].width, c["scene"].height),
        requested_gap_px=32,
    )
    if plan.mode == "BOX":
        safe_img = box(img, dec, plan.gap_px or 0)
        safe_q = q + one
    else:
        safe_img = img
        safe_q = text_hint_for_bbox(q, dec)
    out["SAFE_MARKER"] = (
        safe_img,
        safe_q,
        {
            "policy_mode": plan.mode,
            "target_cells": plan.target_cells,
            "marker_distance_cells": plan.marker_distance_cells,
            "policy_reason": plan.reason,
        },
    )
    for k in PAD_SWEEP: out[f"PAD{k}"] = (box(img, dec, k), q + one, {"gap_px": k})
    return out

def score(a, before):
    a = a.lower(); return "CORRECT" if "yellow" in a else ("STALE" if before.lower() in a else "OTHER")

def make_dets():
    from ads.models.sam3_detector import detect, load
    load(); OUTDIR.mkdir(parents=True, exist_ok=True)
    res = {c["rid"]: [list(map(float, b)) for b in detect(render(c["scene"], c["rgb"])).bboxes] for c in cases()}
    DETS.write_text(json.dumps(res)); print(len(res), "cases cached")

def run(key):
    from ads.models import vlm_zoo as Z
    dets = json.loads(DETS.read_text()); out = OUTDIR / f"{key}.jsonl"
    done = {json.loads(l)["row_id"] for l in out.read_text().splitlines() if l.strip()} if out.exists() else set()
    Z.load(key); n = 0
    with out.open("a") as f:
        for c in cases():
            img = render(c["scene"], c["rgb"]); conds = build_conditions(c, img, dets.get(c["rid"]))
            for name, (im, q, meta) in conds.items():
                rid = f"{c['rid']}#{name}"
                if rid in done: continue
                ans = Z.ask(im, q)
                f.write(json.dumps({"row_id": rid, "case": c["rid"], "model": key, "condition": name, "layout": c["layout"], "predicate": c["pred"],
                                    "color": c["cname"], "decoy_size_px": c["size"], "margin_px": c["margin"], "before": c["before"],
                                    "answer": ans, "outcome": score(ans, c["before"]), **meta}) + "\n"); f.flush(); n += 1
            print(key, c["rid"], n, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--make-dets", action="store_true"); ap.add_argument("--model")
    a = ap.parse_args()
    if a.make_dets: make_dets()
    else: run(a.model)
