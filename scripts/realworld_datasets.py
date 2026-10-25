"""Dataset builders/loaders for the real-image marker-transfer study (scripts/realworld_marker_transfer.py).
Every loader yields dicts: dataset, qid, category, stem (question without options), options (list[str] or None),
label (letter), letters (valid letters), boxes (list of [x1,y1,x2,y2] in ORIGINAL image pixels), get_image() -> PIL RGB.
Prompt text is always  "<stem>\n(A) opt\n(B) opt...\nAnswer with the option's letter from the given choices directly."
(V*Bench uses its own released text verbatim; the marker sentence is inserted before the first "\n(A)").

DATASETS
 vstarbench     craigwu/vstar_bench, 191 questions, boxes from the per-image json (x,y,w,h -> xyxy).
 treebench      HaochenWang/TreeBench (Apache-2.0), TreeBench.tsv, 405 questions; images are base64 in the tsv, target_instances
                = list of xyxy boxes (all boxes marked). Questions with >=1 valid box are used (all 405 have). Options parsed from the
                'multi-choice options' column (lines "A. text" / "A text"; verified contiguous letters, answer inside). For the 68 OCR-type items the stem is the released
                "Recognize the question and options in the image ..." text (question/options also rendered in the image).
 coco_smallcolor  self-constructed from COCO val2017 (annotations CC-BY-4.0; images Flickr/various, NOT copied: only ids/boxes/labels are
                stored in results/raw/realworld/datasets/coco_smallcolor.json, pixels are re-read from HF detection-datasets/coco at run time).
   Object selection (build_coco_smallcolor, seed=0), applied in this order:
     1. annotation not iscrowd, category != 'person' (colour of a person is ill-defined: clothing/skin);
     2. COCO box area w*h <= 2% of the image area, and min(w,h) >= 8 px (so that colour pixels exist);
     3. the category occurs exactly once among ALL annotations (crowd included) of the image ('the <category>' unambiguous);
     4. colour label from pixels inside the box AND the instance polygon mask (segmentation polygons rasterised with PIL);
        pixel -> colour by HSV (h in degrees, s,v in [0,1]), first matching rule wins:
          black  : v < 0.20
          gray   : s < 0.20 and v < 0.80                      (EXCLUDED from the non-gray denominator)
          white  : s < 0.20 and v >= 0.80
          other  : hue in [15,45) and v < 0.55 (brown); hue in [330,345) (pink/magenta); hue<15 or >=345 with s<0.45 and v>0.60 (pink);
                   (counted as non-gray pixels but belong to none of the 8 labels, i.e. make purity stricter)
          red    : h<15 or h>=345 ; orange: 15<=h<45 ; yellow: 45<=h<70 ; green: 70<=h<170 ; blue: 170<=h<260 ; purple: 260<=h<330
        keep the object iff #non-gray pixels >= 20, the most frequent of the 8 colours has >=60% of the non-gray pixels and covers
        >=15% of ALL region pixels (gray included); that colour is the label.
     5. per category cap of 30 (seeded random pick), then seeded shuffle of the union and first 600 kept (sorted by id afterwards).
   4-way multiple choice 'What is the color of the <category>?': the 3 distractors are the first 3 of a per-question seeded permutation of
   the 7 other colours; the correct letter position is drawn by the same per-question RNG (seed = 1000003*seed + ann_id).
"""
from __future__ import annotations
import base64, csv, glob, io, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "realworld"
COCO_JSON = RAW / "datasets" / "coco_smallcolor.json"
HF = Path.home() / ".cache/huggingface/hub"
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "black", "white"]
LET = "ABCDEFGHIJK"

def vstar_dir() -> Path: return Path(glob.glob(str(HF / "datasets--craigwu--vstar_bench/snapshots/*"))[0])

def load_vstarbench():
    D = vstar_dir(); out = []
    for l in (D / "test_questions.jsonl").read_text().splitlines():
        if not l.strip(): continue
        q = json.loads(l); meta = json.loads((D / q["image"]).with_suffix(".json").read_text())
        boxes = [[x, y, x + w, y + h] for x, y, w, h in meta["bbox"]]
        out.append(dict(dataset="vstarbench", qid=str(q["question_id"]), category=q["category"], full_text=q["text"], stem=None, options=None,
                        label=q["label"], letters="ABCD", boxes=boxes, get_image=(lambda p=D / q["image"]: Image.open(p).convert("RGB"))))
    return out

def load_treebench():
    csv.field_size_limit(10 ** 9)
    f = glob.glob(str(HF / "datasets--HaochenWang--TreeBench/snapshots/*/TreeBench.tsv"))[0]
    out = []
    for r in csv.DictReader(open(f), delimiter="\t"):
        boxes = [list(map(float, b)) for b in json.loads(r["target_instances"])]
        if not boxes: continue
        txt = r["multi-choice options"]; marks = []; pos = 0
        for L_ in LET:  # sequential scan for markers "A." / "A " (letters in order, preceded by start/whitespace)
            mm = re.compile(r"(?:^|\s)" + L_ + r"[.\s]\s*").search(txt, pos)
            if not mm: break
            marks.append((mm.start(), mm.end())); pos = mm.end()
        opts = [txt[e:(marks[i + 1][0] if i + 1 < len(marks) else len(txt))].strip() for i, (_, e) in enumerate(marks)]
        assert len(opts) >= 2 and r["answer"] in LET[:len(opts)], r["index"]
        out.append(dict(dataset="treebench", qid=str(r["index"]), category=r["category"], full_text=None, stem=r["question"].strip(), options=opts,
                        label=r["answer"], letters=LET[:len(opts)], boxes=boxes,
                        get_image=(lambda b=r["image"]: Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB"))))
    return out

# ---------------- COCO-SmallColor ----------------
def pixel_colors(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8 (N,3) -> array of labels: 8 colour names, 'gray', 'other'."""
    x = rgb.astype(np.float64) / 255; mx = x.max(1); mn = x.min(1); d = mx - mn
    v = mx; s = np.where(mx > 0, d / np.maximum(mx, 1e-9), 0.0)
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    h = np.zeros(len(x)); m = d > 0
    rm = m & (mx == r); gm = m & (mx == g) & ~rm; bm = m & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / d[rm])) % 360; h[gm] = 60 * ((b[gm] - r[gm]) / d[gm]) + 120; h[bm] = 60 * ((r[bm] - g[bm]) / d[bm]) + 240
    lab = np.full(len(x), "other", dtype=object)
    red = (h < 15) | (h >= 345)
    lab[red] = "red"; lab[(h >= 15) & (h < 45)] = "orange"; lab[(h >= 45) & (h < 70)] = "yellow"; lab[(h >= 70) & (h < 170)] = "green"
    lab[(h >= 170) & (h < 260)] = "blue"; lab[(h >= 260) & (h < 330)] = "purple"
    lab[(h >= 15) & (h < 45) & (v < 0.55)] = "other"; lab[(h >= 330) & (h < 345)] = "other"; lab[red & (s < 0.45) & (v > 0.60)] = "other"
    lab[s < 0.20] = "gray"; lab[(s < 0.20) & (v >= 0.80)] = "white"; lab[v < 0.20] = "black"
    return lab

def colour_label(rgb: np.ndarray):
    lab = pixel_colors(rgb); n = len(lab); ng = lab != "gray"; nng = int(ng.sum())
    if nng < 20: return None, None
    cnt = Counter(lab[ng].tolist()); c, k = max(((c, cnt[c]) for c in COLORS), key=lambda t: t[1])
    if k / nng >= 0.60 and k / n >= 0.15: return c, dict(purity=k / nng, coverage=k / n, n=n)
    return None, None

def coco_parquets():
    from huggingface_hub import list_repo_files, hf_hub_download
    return sorted(hf_hub_download("detection-datasets/coco", f, repo_type="dataset") for f in list_repo_files("detection-datasets/coco", repo_type="dataset") if f.startswith("data/val-"))

def fetch_coco_images(ids):
    import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
    ids = set(ids); out = {}
    for p in coco_parquets():
        t = pq.read_table(p, columns=["image_id", "image"]); sel = t.filter(pc.is_in(t["image_id"], value_set=pa.array(sorted(ids))))
        for row in sel.to_pylist(): out[row["image_id"]] = row["image"]["bytes"]
    miss = ids - set(out); assert not miss, f"missing coco images {sorted(miss)[:5]}"
    return out

def build_coco_smallcolor(ann_json: str, seed: int = 0, cap: int = 30, n_max: int = 600):
    A = json.load(open(ann_json)); cats = {c["id"]: c["name"] for c in A["categories"]}
    imgs = {i["id"]: i for i in A["images"]}; per_img_cat = Counter((a["image_id"], a["category_id"]) for a in A["annotations"])
    cand = [a for a in A["annotations"] if not a["iscrowd"] and cats[a["category_id"]] != "person" and isinstance(a["segmentation"], list)
            and per_img_cat[(a["image_id"], a["category_id"])] == 1 and a["bbox"][2] * a["bbox"][3] <= 0.02 * imgs[a["image_id"]]["width"] * imgs[a["image_id"]]["height"]
            and min(a["bbox"][2], a["bbox"][3]) >= 8]
    print("stage 1-3 candidates", len(cand), flush=True)
    byimg = defaultdict(list)
    for a in cand: byimg[a["image_id"]].append(a)
    import pyarrow.parquet as pq
    keep = []; stats = Counter(); seen = set()
    for p in coco_parquets():
        pf = pq.ParquetFile(p)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image_id", "image", "width", "height"]).to_pylist()
            for row in t:
                if row["image_id"] not in byimg: continue
                seen.add(row["image_id"])
                im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"); arr = np.asarray(im)
                assert im.size == (imgs[row["image_id"]]["width"], imgs[row["image_id"]]["height"])
                for a in byimg[row["image_id"]]:
                    m = Image.new("L", im.size, 0); dr = ImageDraw.Draw(m)
                    for poly in a["segmentation"]:
                        if len(poly) >= 6: dr.polygon(poly, fill=1, outline=1)
                    x, y, w, h = a["bbox"]; sub = np.zeros(im.size[::-1], bool); X1, Y1, X2, Y2 = int(x), int(y), int(np.ceil(x + w)), int(np.ceil(y + h))
                    sub[Y1:Y2, X1:X2] = True; reg = sub & (np.asarray(m) > 0)
                    if reg.sum() < 20: stats["empty_mask"] += 1; continue
                    c, info = colour_label(arr[reg])
                    if c is None: stats["colour_filtered"] += 1; continue
                    keep.append(dict(ann_id=a["id"], image_id=a["image_id"], category=cats[a["category_id"]], bbox_xywh=[round(v, 2) for v in a["bbox"]],
                                     width=im.width, height=im.height, color=c, purity=round(info["purity"], 4), coverage=round(info["coverage"], 4), region_px=info["n"]))
    assert seen == set(byimg), f"{len(set(byimg) - seen)} candidate images missing from parquets"
    print("after colour filter", len(keep), dict(stats), flush=True)
    rng = random.Random(seed); bycat = defaultdict(list)
    for k in sorted(keep, key=lambda k: k["ann_id"]): bycat[k["category"]].append(k)
    pick = []
    for c in sorted(bycat): L = bycat[c][:]; rng.shuffle(L); pick += L[:cap]
    rng.shuffle(pick); pick = sorted(pick[:n_max], key=lambda k: k["ann_id"])
    for k in pick:
        r = random.Random(1000003 * seed + k["ann_id"]); others = [c for c in COLORS if c != k["color"]]; r.shuffle(others)
        opts = others[:3]; pos = r.randrange(4); opts.insert(pos, k["color"]); k["options"] = opts; k["label"] = LET[pos]
    meta = dict(source="COCO val2017 (instances_val2017.json CC-BY-4.0; images via HF detection-datasets/coco, not copied)", seed=seed, cap_per_category=cap,
                n_max=n_max, n_candidates_stage123=len(cand), n_after_colour_filter=len(keep), filter_stats=dict(stats), n_selected=len(pick))
    COCO_JSON.write_text(json.dumps(dict(meta=meta, items=pick), indent=1)); print(meta); return pick

def load_coco_smallcolor():
    J = json.loads(COCO_JSON.read_text())["items"]; imgs = fetch_coco_images([k["image_id"] for k in J]); out = []
    for k in J:
        x, y, w, h = k["bbox_xywh"]
        out.append(dict(dataset="coco_smallcolor", qid=str(k["ann_id"]), category=k["category"], full_text=None, stem=f"What is the color of the {k['category']}?",
                        options=k["options"], label=k["label"], letters="ABCD", boxes=[[x, y, x + w, y + h]],
                        get_image=(lambda b=imgs[k["image_id"]]: Image.open(io.BytesIO(b)).convert("RGB"))))
    return out

LOADERS = dict(vstarbench=load_vstarbench, treebench=load_treebench, coco_smallcolor=load_coco_smallcolor)

if __name__ == "__main__":
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--build-coco", metavar="instances_val2017.json"); a = ap.parse_args()
    if a.build_coco: build_coco_smallcolor(a.build_coco)
