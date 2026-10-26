"""Detector-box versus oracle-box evaluation on existing real-image records."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from realworld_datasets import LOADERS
from realworld_marker_transfer import build_text

OUT = ROOT / "results" / "raw" / "real_detector_vs_oracle"
LONG = {"vstarbench": 1792, "treebench": 1792, "coco_smallcolor": 1024}
MARK = (255, 0, 255)


def draw_box(image: Image.Image, bboxes: list[list[float]]) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for bbox in bboxes:
        draw.rectangle(bbox, outline=MARK, width=max(2, round(max(out.size) * 2 / 512)))
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def xywh_to_xyxy(box):
    """Convert dataset [x, y, width, height] boxes to pixel-corner boxes."""
    x, y, w, h = map(float, box)
    if w < 0 or h < 0:
        raise ValueError(f"negative box extent: {box}")
    return [x, y, x + w, y + h]


def resize_boxes(boxes, source_size, target_size):
    """Scale original-image xyxy boxes to the resized image coordinates."""
    sw, sh = source_size
    tw, th = target_size
    if sw <= 0 or sh <= 0 or tw <= 0 or th <= 0:
        raise ValueError("image dimensions must be positive")
    sx, sy = tw / sw, th / sh
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]


def clip_box(box, image_size):
    width, height = image_size
    x1, y1, x2, y2 = box
    return [max(0.0, min(width, x1)), max(0.0, min(height, y1)),
            max(0.0, min(width, x2)), max(0.0, min(height, y2))]


def ask(zoo, image, text):
    return zoo.ask(image, text, max_new_tokens=8).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen25vl_3b")
    ap.add_argument("--detector", choices=["florence"], default="florence")
    ap.add_argument("--datasets", default="vstarbench,treebench")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    from ads.models import vlm_zoo as zoo
    from ads.models.florence2_detector import detect, load as detector_load
    zoo.load(args.model)
    detector_load()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets.split(","):
        items = LOADERS[ds]()[:args.limit]
        path = OUT / f"{ds}_{args.model}_{args.detector}.jsonl"
        done = {json.loads(x)["row_id"] for x in path.read_text().splitlines() if x.strip()} if path.exists() else set()
        with path.open("a") as f:
            for n, item in enumerate(items):
                im0 = item["get_image"]()
                scale = LONG[ds] / max(im0.size)
                image = im0.resize((round(im0.width * scale), round(im0.height * scale)), Image.Resampling.LANCZOS)
                gt = resize_boxes(item["boxes"], im0.size, image.size)
                gt = [clip_box(b, image.size) for b in gt]
                target = gt[0]
                det = detect(image, prompt=item["category"])
                pred_boxes = det.bboxes
                # All category-conditioned detections are passed through end-to-end.
                # Matching to ground truth is diagnostic only and never selects a box.
                coords_gt = f"The target object is located at pixel box ({','.join(str(round(x)) for x in target)})."
                coords_pred = (
                    "The detector predicted candidate boxes at pixel boxes "
                    + ", ".join(f"({','.join(str(round(x)) for x in b)})" for b in pred_boxes)
                    + "."
                    if pred_boxes else "The detector did not return a target box."
                )
                variants = {
                    "NONE": (image, build_text(item)),
                    "ORACLE_BOX": (draw_box(image, gt), build_text(item, "The target object is marked with a magenta box.")),
                    "DETECTOR_BOX": (draw_box(image, pred_boxes), build_text(item, "The target object is marked with a magenta box.")),
                    "ORACLE_TEXT": (image, build_text(item, coords_gt)),
                    "DETECTOR_TEXT": (image, build_text(item, coords_pred)),
                }
                for cond, (im, prompt) in variants.items():
                    rid = f"{ds}:{item['qid']}#{cond}"
                    if rid in done:
                        continue
                    t = time.time()
                    answer = ask(zoo, im, prompt)
                    a = answer.upper().lstrip("( ")
                    pred_letter = a[:1] if a[:1] in item["letters"] else "?"
                    f.write(json.dumps({
                        "row_id": rid, "dataset": ds, "qid": item["qid"], "condition": cond,
                        "model": args.model, "detector": args.detector, "answer": answer,
                        "pred": pred_letter, "label": item["label"], "correct": int(pred_letter == item["label"]),
                        "gt_box": gt, "pred_boxes": pred_boxes,
                        "best_iou": max((max(iou(a, b) for b in pred_boxes) for a in gt), default=0.0),
                        "detector_found": bool(pred_boxes), "detector_confidence": det.scores if hasattr(det, "scores") else None,
                        "latency": round(time.time() - t, 3),
                    }) + "\n")
                    f.flush()
                print(ds, n, item["qid"], "detected", bool(pred_boxes), "best_iou",
                      round(max((max(iou(a, b) for b in pred_boxes) for a in gt), default=0.0), 3), flush=True)


if __name__ == "__main__":
    main()
