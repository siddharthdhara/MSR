"""Persist ViP-LLaVA HF generation diagnostics for the compatibility audit."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, VipLlavaForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw" / "mark_aware" / "vip_hf_diagnostics.json"


def main():
    model_id = "llava-hf/vip-llava-7b-hf"
    processor = AutoProcessor.from_pretrained(model_id)
    model = VipLlavaForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto"
    ).eval()
    rows = []
    for path in ("/tmp/ads_clean.png", "/tmp/ads_box.png"):
        prompt = "USER: <image>\nWhich object is at the topmost position? Answer with one color. ASSISTANT:"
        inputs = processor(text=prompt, images=Image.open(path), return_tensors="pt")
        input_shapes = {k: list(v.shape) for k, v in inputs.items() if hasattr(v, "shape")}
        input_ids = inputs["input_ids"][0].tolist()
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=32, do_sample=False,
                return_dict_in_generate=True, output_scores=True
            )
        new_ids = generated.sequences[:, inputs["input_ids"].shape[1]:]
        rows.append({
            "model": model_id,
            "image": path,
            "prompt": prompt,
            "input_token_ids_prefix": input_ids[:32],
            "prompt_length": len(input_ids),
            "input_shapes": input_shapes,
            "pixel_dtype_before_model": "float32",
            "model_dtype": str(model.dtype),
            "device": str(model.device),
            "eos_token_id": processor.tokenizer.eos_token_id,
            "pad_token_id": processor.tokenizer.pad_token_id,
            "generated_length": int(new_ids.shape[1]),
            "generated_token_ids": new_ids[0].tolist(),
            "decoded_with_special_tokens": processor.batch_decode(
                new_ids, skip_special_tokens=False
            )[0],
            "decoded_without_special_tokens": processor.batch_decode(
                new_ids, skip_special_tokens=True
            )[0],
            "n_generation_scores": len(generated.scores),
        })
    OUT.write_text(json.dumps(rows, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
