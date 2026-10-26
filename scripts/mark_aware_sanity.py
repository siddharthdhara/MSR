"""Reproducible sanity tests for the official ViP-LLaVA and SoM-LLaVA checkpoints."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import (
    AutoProcessor,
    LlavaForConditionalGeneration,
    VipLlavaForConditionalGeneration,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from ads.scene_graph.generator import COLOR_RGB

OUT = ROOT / "results" / "raw" / "mark_aware_sanity"
OUT.mkdir(parents=True, exist_ok=True)


def tagged(image: Image.Image, boxes: list[tuple[int, int, int, int]], tag: int) -> Image.Image:
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    x1, y1, x2, y2 = boxes[tag]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = 9
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    text = str(tag + 1)
    bb = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2 - 1), text, fill=(0, 0, 0), font=font)
    return out


def scene_case(seed: int, target: int | None = None) -> dict:
    c = make(seed)
    image = render_v(c["scene"], COLOR_RGB["yellow"])
    boxes = [o.bbox() for o in c["scene"].objects]
    target = len(boxes) - 1 if target is None else target
    return {
        "seed": seed,
        "question": c["question"],
        "answer": c["before"],
        "image": image,
        "boxes": boxes,
        "target": target,
        "target_size": c["size"],
    }


def run_som(cases: list[dict]) -> list[dict]:
    model_id = "zzxslp/som-llava-v1.5-13b-hf"
    processor = AutoProcessor.from_pretrained(model_id)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    processor.patch_size = model.config.vision_config.patch_size
    processor.num_additional_image_tokens = 1
    processor.vision_feature_select_strategy = "default"
    rows = []
    for c in cases:
        variants = {
            "clean": (c["image"], f"USER: <image>\n{c['question']} ASSISTANT:"),
            "correct_tag": (
                tagged(c["image"], c["boxes"], c["target"]),
                "USER: <image>\nWhich colour is the object marked with tag "
                f"[{c['target'] + 1}]? Answer with one colour word. ASSISTANT:",
            ),
            "wrong_tag": (
                tagged(c["image"], c["boxes"], 0 if c["target"] != 0 else 1),
                "USER: <image>\nWhich colour is the object marked with tag "
                f"[{(0 if c['target'] != 0 else 1) + 1}]? Answer with one colour word. ASSISTANT:",
            ),
        }
        for name, (image, prompt) in variants.items():
            path = OUT / f"som_{c['seed']}_{name}.png"
            image.save(path)
            inputs = processor(text=prompt, images=image, return_tensors="pt")
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            decoded = processor.batch_decode(
                output, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            rows.append({
                "model": model_id,
                "seed": c["seed"],
                "target": c["target"] + 1,
                "answer": c["answer"],
                "target_size": c["target_size"],
                "condition": name,
                "prompt": prompt,
                "image": str(path.relative_to(ROOT)),
                "prediction": decoded,
            })
    del model
    torch.cuda.empty_cache()
    return rows


def main() -> None:
    cases = [
        scene_case(0),
        scene_case(1),
        scene_case(2, target=0),
        scene_case(3),
        scene_case(5),
    ]
    rows = run_som(cases)
    (OUT / "som_predictions.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
