"""Render ground-truth and detector candidate overlays from saved records."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from realworld_datasets import LOADERS
from real_detector_vs_oracle import LONG, resize_boxes, clip_box


def draw(image, boxes, color, width=4):
    out = image.copy()
    d = ImageDraw.Draw(out)
    for box in boxes:
        d.rectangle(box, outline=color, width=width)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=ROOT / "results/raw/real_detector_vs_oracle")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/diagnostics/detector_overlays")
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.input_dir.glob("*_qwen25vl_3b_florence.jsonl")):
        dataset = path.name.split("_", 1)[0]
        items = {str(x["qid"]): x for x in LOADERS[dataset]()}
        records = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["condition"] == "DETECTOR_BOX":
                records[row["qid"]] = row
        for qid, row in records.items():
            item = items[qid]
            source = item["get_image"]()
            scale = LONG[dataset] / max(source.size)
            image = source.resize(
                (round(source.width * scale), round(source.height * scale)),
                Image.Resampling.LANCZOS,
            )
            gt = [clip_box(b, image.size) for b in resize_boxes(item["boxes"], source.size, image.size)]
            pred = [clip_box(b, image.size) for b in row["pred_boxes"]]
            overlay = draw(draw(image, gt, (0, 255, 0)), pred, (255, 0, 255))
            overlay.save(args.output_dir / f"{dataset}_{qid}.png")


if __name__ == "__main__":
    main()
