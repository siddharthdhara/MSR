"""GRIT (Fan et al., NeurIPS 2025; github.com/UCSB-AI/GRIT, MIT) on one PIL image.
Checkpoint yfan1997/GRIT-20-Qwen2.5-VL-3B (Qwen2.5-VL-3B trained with GRPO to interleave <think> text with 'bbox_2d' boxes,
then <rethink>, then <answer>). Follows the repo README "Inference" snippet / gradio_qwen.py exactly: user text
"Question: {q}" + the GRIT think/rethink prompt suffix, processor min/max pixels 128*28*28 / 512*28*28, max_new_tokens=1024,
temperature 0.001 / top_k 1 (== greedy; we use do_sample=False). GRIT is single-pass: the grounded boxes are generated as text
inside the reasoning chain and are NOT re-cropped and fed back (official behaviour), so `n_boxes` counts boxes in the output.
Matched control: `ask(..., grit_prompt=False)` = same checkpoint on the bare question (no think/bbox/rethink suffix).
Deviations: sdpa attention instead of flash_attention_2; generate(use_cache=True) explicitly, because the checkpoint config has use_cache=null and transformers 4.57 then produces garbage (observed). Run ONLY in .venv_grit."""
from __future__ import annotations
import re, sys
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "vendor_grit"))
import grit_prompts as P
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_ID = "yfan1997/GRIT-20-Qwen2.5-VL-3B"
_state = {}

def load():
    if not _state:
        proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=P.MIN_PIXELS, max_pixels=P.MAX_PIXELS)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
        _state.update(proc=proc, model=model)
    return _state

@dataclass
class GRITAnswer:
    answer: str
    n_boxes: int
    bboxes: list = field(default_factory=list)     # in the processor's resized-image pixel coordinates
    proc_size: list = field(default_factory=list)  # [W, H] seen by the model
    output: str = ""

def _answer(out, strict):
    if "<answer>" in out:
        a = out.split("<answer>")[-1]
        return a.split("</answer>")[0].strip()
    return "" if strict else out.strip()   # GRIT prompt without an <answer> tag = no answer (reasoning text must not be scored)

@torch.inference_mode()
def ask(img: Image.Image, question: str, grit_prompt: bool = True) -> GRITAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    text = f"Question: {question}{P.PROMPT_SUFFIX}" if grit_prompt else question
    messages = [{"role": "user", "content": [{"type": "image", "image": img.convert("RGB")}, {"type": "text", "text": text}]}]
    chat = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(messages)
    inputs = proc(text=[chat], images=imgs, videos=vids, padding=True, return_tensors="pt").to(model.device)
    gen = model.generate(**inputs, max_new_tokens=P.MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True)
    out = proc.batch_decode(gen[:, inputs.input_ids.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    bboxes = []
    for m in P.BBOX_REGEX.findall(out):
        try: bboxes.append(tuple(map(int, m.split(","))))
        except ValueError: pass
    th, tw = [int(x) * 14 for x in inputs["image_grid_thw"][0][-2:]]
    return GRITAnswer(answer=_answer(out, grit_prompt), n_boxes=len(bboxes), bboxes=[list(b) for b in bboxes], proc_size=[tw, th], output=out)
