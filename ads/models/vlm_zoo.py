"""Uniform HF chat-template wrapper for the open VLM families used in the marker study. Frozen greedy decoding.
Every model is loaded with AutoModelForImageTextToText + AutoProcessor (bf16, one GPU); no per-family prompt engineering
beyond each checkpoint's own chat template."""
from __future__ import annotations
import gc
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ZOO = {  # key -> (HF id, family, params(B))
    "qwen25vl_3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL", 3.0),
    "qwen25vl_7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL", 7.0),
    "qwen3vl_4b": ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3-VL", 4.0),
    "qwen3vl_8b": ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL", 8.0),
    "internvl3_2b": ("OpenGVLab/InternVL3-2B-hf", "InternVL3", 2.0),
    "internvl3_8b": ("OpenGVLab/InternVL3-8B-hf", "InternVL3", 8.0),
    "llavaov_0.5b": ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "LLaVA-OneVision", 0.5),
    "llavaov_7b": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", "LLaVA-OneVision", 7.0),
    "smolvlm2_2b": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "SmolVLM2", 2.2),
}
_S: dict = {}

def load(key: str):
    hf, _, _ = ZOO[key]
    _S.clear(); gc.collect(); torch.cuda.empty_cache()
    _S["model"] = AutoModelForImageTextToText.from_pretrained(hf, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    _S["proc"] = AutoProcessor.from_pretrained(hf)
    _S["key"] = key

@torch.no_grad()
def ask(img: Image.Image, question: str, max_new_tokens: int = 32) -> str:
    m, p = _S["model"], _S["proc"]
    conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
    inputs = p.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(m.device)
    if "pixel_values" in inputs: inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    _S["last_ntok"] = int(inputs["input_ids"].shape[1])
    out = m.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    return p.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

@torch.no_grad()
def ask_multi(imgs, question: str, max_new_tokens: int = 32) -> str:
    m, p = _S["model"], _S["proc"]
    conv = [{"role": "user", "content": [{"type": "image", "image": i} for i in imgs] + [{"type": "text", "text": question}]}]
    inputs = p.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(m.device)
    if "pixel_values" in inputs: inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    _S["last_ntok"] = int(inputs["input_ids"].shape[1])
    out = m.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
    return p.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

@torch.no_grad()
def ask_conf(img, question: str):
    """greedy first-token answer + softmax confidence (max prob of first generated token) for risk-coverage analysis"""
    m, p = _S["model"], _S["proc"]
    conv = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]
    inputs = p.apply_chat_template(conv, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(m.device)
    if "pixel_values" in inputs: inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    out = m.generate(**inputs, max_new_tokens=32, do_sample=False, temperature=None, top_p=None, top_k=None, output_scores=True, return_dict_in_generate=True)
    seq = out.sequences[:, inputs["input_ids"].shape[1]:]
    conf = torch.softmax(out.scores[0][0].float(), -1).max().item()
    return p.batch_decode(seq, skip_special_tokens=True)[0].strip(), conf, int(inputs["input_ids"].shape[1])

def last_ntok() -> int: return _S.get("last_ntok", -1)
