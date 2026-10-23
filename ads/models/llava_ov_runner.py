"""Second model family runner (HANDOFF.md step 3: cross-model evidence).

LLaVA-OneVision-0.5B (llava-hf/llava-onevision-qwen2-0.5b-ov-hf), Apache-2.0,
ungated, real HF checkpoint -- NOT the same architecture/vision-tower family
as Qwen2.5-VL (LLaVA-OneVision uses a SigLIP vision encoder + Qwen2 LM,
AnyRes tiling preprocessing, distinct from Qwen2.5-VL's native-resolution
ViT with 2D-RoPE patchify). This is the TASK_LIST sec.7 "at least 3 different
open VLM families" requirement, started with family #2 of >=3 (family #3
NOT STARTED this session).

Frozen greedy decoding, same discipline as ads/models/qwen25vl_runner.py, to
keep comparisons controlled (CLAUDE.md sec.6/TASK_LIST sec.8: "freeze model
decoding for controlled comparison").
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"

_model = None
_processor = None


def load():
    global _model, _processor
    if _model is None:
        _model = LlavaOnevisionForConditionalGeneration.from_pretrained(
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
    max_new_tokens: int


@torch.no_grad()
def ask(img: Image.Image, question: str, max_new_tokens: int = 64) -> ModelAnswer:
    model, processor = load()
    conversation = [
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": question},
        ]}
    ]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=img, text=prompt, return_tensors="pt").to(model.device, torch.bfloat16)
    out_ids = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
    )
    trimmed = out_ids[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    return ModelAnswer(question=question, raw_output=decoded, max_new_tokens=max_new_tokens)
