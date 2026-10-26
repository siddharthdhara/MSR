"""Matched ADS-Scale evaluation for official mark-aware checkpoints.

This runner keeps the common synthetic scene IDs and scoring definition, while
also preserving each model's native prompt condition. It intentionally does
not call a generic chat wrapper: ViP-LLaVA uses its official conversation
template and SoM-LLaVA uses the released HF prompt format.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from ads.scene_graph.generator import COLOR_RGB
from scripts.marker_study import arrow, box, score

OUT = ROOT / "results" / "raw" / "mark_aware"


def tag_image(image: Image.Image, bbox: tuple[int, int, int, int], tag: int) -> Image.Image:
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    x1, y1, x2, y2 = bbox
    cx, cy, r = (x1 + x2) // 2, (y1 + y2) // 2, 9
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill="white", outline="black", width=2)
    text = str(tag)
    tb = draw.textbbox((0, 0), text, font=font)
    draw.text((cx - (tb[2] - tb[0]) / 2, cy - (tb[3] - tb[1]) / 2 - 1), text, fill="black", font=font)
    return out


def load_vip():
    from transformers import AutoProcessor, VipLlavaForConditionalGeneration
    mid = "llava-hf/vip-llava-7b-hf"
    return mid, AutoProcessor.from_pretrained(mid), VipLlavaForConditionalGeneration.from_pretrained(
        mid, dtype=torch.float16, device_map="auto"
    ).eval()


def load_som():
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    mid = "zzxslp/som-llava-v1.5-13b-hf"
    proc = AutoProcessor.from_pretrained(mid)
    model = LlavaForConditionalGeneration.from_pretrained(
        mid, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    proc.patch_size = model.config.vision_config.patch_size
    proc.num_additional_image_tokens = 1
    proc.vision_feature_select_strategy = "default"
    return mid, proc, model


def ask_vip(proc, model, image, question):
    prompt = f"USER: <image>\n{question} ASSISTANT:"
    inputs = proc(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
    text = proc.batch_decode(
        out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()
    return text, prompt


def ask_som(proc, model, image, question):
    prompt = f"USER: <image>\n{question} ASSISTANT:"
    inputs = proc(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
    text = proc.batch_decode(
        out, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    # LLaVA HF generation may return the prompt plus the completion. Keep
    # scoring restricted to the generated answer rather than echoed USER text.
    if "ASSISTANT:" in text:
        text = text.rsplit("ASSISTANT:", 1)[-1].strip()
    return text, prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["vip", "som"], required=True)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    model_id, proc, model = load_vip() if args.model == "vip" else load_som()
    out_path = OUT / f"{args.model}_adsscale.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {
        json.loads(line)["row_id"]
        for line in out_path.read_text().splitlines()
        if line.strip()
    } if out_path.exists() else set()
    conditions = ("NONE", "SENT_ONLY", "BOX6", "PAD32", "TEXT_COORD", "NATIVE_MARK")
    with out_path.open("a") as f:
        for seed in range(args.n):
            c = make(seed)
            image = render_v(c["scene"], COLOR_RGB["yellow"], texture_seed=seed if c["textured"] else None)
            dec = c["scene"].objects[-1]
            bb = dec.bbox()
            q = c["question"]
            images = {
                "NONE": image,
                "SENT_ONLY": image,
                "BOX6": box(image, bb, 6),
                "PAD32": box(image, bb, 32),
                "TEXT_COORD": image,
                "NATIVE_MARK": tag_image(image, bb, len(c["scene"].objects)),
            }
            questions = {
                "NONE": q,
                "SENT_ONLY": q + " I have marked 1 object.",
                "BOX6": q + " I have marked 1 object.",
                "PAD32": q + " I have marked 1 object.",
                "TEXT_COORD": q + f" The target object is in pixel box {bb}.",
                "NATIVE_MARK": (
                    "Which colour is the object marked with tag "
                    f"[{len(c['scene'].objects)}]? Answer with one colour word."
                ),
            }
            for condition in conditions:
                rid = f"{seed}#{condition}"
                if rid in done:
                    continue
                t0 = time.time()
                answer, prompt = (
                    ask_vip(proc, model, images[condition], questions[condition])
                    if args.model == "vip"
                    else ask_som(proc, model, images[condition], questions[condition])
                )
                f.write(json.dumps({
                    "row_id": rid, "model": model_id, "scene": seed,
                    "condition": condition, "decoy_size_px": c["size"],
                    "answer": answer, "gold": c["before"],
                    "outcome": score(answer, c["before"]), "prompt": prompt,
                    "latency": round(time.time() - t0, 3),
                    "native_protocol": args.model == "som" and condition == "NATIVE_MARK",
                }) + "\n")
                f.flush()
            if seed % 10 == 0:
                print(args.model, seed, flush=True)


if __name__ == "__main__":
    main()
