"""First real GPU forward-pass runner for this project (P06/F2 continuation).

Loads actual Qwen2.5-VL-3B-Instruct weights (bf16, cuda:0) and runs greedy
(temperature=0) generation on an image + question. This is the "realized
model failure" evidence class distinct from the processor-tensor collision
evidence in ads/interfaces/qwen25vl.py (CLAUDE.md sec.3: "evaluate both
model/interface collision phenomena and realized model failures, which are
different evidence classes").

Decoding is frozen (greedy, fixed max_new_tokens) per TASK_LIST sec.8
"freeze model decoding ... for controlled comparison."
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

_model = None
_processor = None


def load():
    global _model, _processor
    if _model is None:
        _model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0"
        )
        _model.eval()
    if _processor is None:
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
    return _model, _processor


@dataclass
class ModelAnswer:
    question: str
    raw_output: str
    image_grid_thw: tuple[int, ...]
    max_new_tokens: int


@torch.no_grad()
def ask(img: Image.Image, question: str, max_new_tokens: int = 64) -> ModelAnswer:
    model, processor = load()
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": question},
        ]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    out_ids = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
    )
    trimmed = out_ids[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    grid = tuple(inputs["image_grid_thw"][0].tolist())
    return ModelAnswer(question=question, raw_output=decoded, image_grid_thw=grid, max_new_tokens=max_new_tokens)
