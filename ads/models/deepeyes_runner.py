"""DeepEyes (Zheng et al., ICLR 2026; github.com/Visual-Agent/DeepEyes, Apache-2.0) inference on a
single PIL image. The released checkpoint (ChenShawn/DeepEyes-7B, Apache-2.0, Qwen2.5-VL-7B based) is
RL-trained to call `image_zoom_in_tool`. We re-implement the repo's rollout loop (verl/workers/agent/
envs/mm_process_engine/visual_toolbox_v2.py) with plain transformers generation, using its exact system
prompt / user suffix (ads/models/deepeyes_prompts.json, copied from prompt.py) and its exact bbox
validation/resizing and tool-response format:
  generate -> if <answer> present: stop; else parse last <tool_call>, crop ORIGINAL image by bbox_2d,
  append "<tool_response><image>USER_PROMPT_V2</tool_response>" as a user turn, continue (max_turns).
This is a re-implementation of the loop, not the official verl/vLLM rollout. Documented deviations: HF generate
(greedy) instead of vLLM; generation is stopped at "</tool_call>" (observed with HF generate: without it the
model keeps emitting repeated tool-call text and junk tokens after </tool_call> instead of ending its turn;
the official env uses the last <tool_call> in the text, so stopping at the first is a deliberate, noted choice).
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from math import ceil, floor
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "ChenShawn/DeepEyes-7B"
_P = json.loads((Path(__file__).parent / "deepeyes_prompts.json").read_text())
SYSTEM, USER_SUFFIX = _P["system"], _P["user_suffix"]
_state = {}

def load():
    if not _state:
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
        _state.update(proc=proc, model=model)
    return _state

def _validate(l, t, r, b):
    try:
        assert l < r and b > t
        h, w = b - t, r - l
        assert max(h, w) / min(h, w) <= 100 and min(h, w) > 30
        return True
    except Exception:
        return False

def maybe_resize_bbox(l, t, r, b, W, H):
    l, t, r, b = max(0, l), max(0, t), min(W, r), min(H, b)
    if not _validate(l, t, r, b):
        return None
    h, w = b - t, r - l
    if h < 28 or w < 28:
        cx, cy = (l + r) / 2.0, (t + b) / 2.0
        ratio = 28 / min(h, w)
        hh, hw = ceil(h * ratio * 0.5), ceil(w * ratio * 0.5)
        nl, nr, nt, nb = floor(cx - hw), ceil(cx + hw), floor(cy - hh), ceil(cy + hh)
        return [nl, nt, nr, nb] if _validate(nl, nt, nr, nb) else None
    return [l, t, r, b]

@dataclass
class DEAnswer:
    answer: str | None
    n_tool_calls: int
    bboxes: list = field(default_factory=list)
    transcript: str = ""

@torch.inference_mode()
def ask(img: Image.Image, question: str, max_turns: int = 5, max_new_tokens: int = 512) -> DEAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    img = img.convert("RGB")
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question + USER_SUFFIX}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images, bboxes, n_tools, transcript = [img], [], 0, ""
    for _ in range(max_turns):
        inputs = proc(text=[prompt], images=images, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             stop_strings=["</tool_call>", "</answer>"], tokenizer=proc.tokenizer)
        gen = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        transcript += gen + "\n---\n"
        ans = re.findall(r"<answer>(.*?)</answer>", gen, re.DOTALL)
        if ans:
            return DEAnswer(ans[-1].strip(), n_tools, bboxes, transcript)
        call = re.findall(r"<tool_call>(.*?)</tool_call>", gen, re.DOTALL)
        if not call:
            return DEAnswer(None, n_tools, bboxes, transcript)
        prompt += gen + "<|im_end|>"
        try:
            tc = json.loads(call[-1].strip())
            assert tc["name"] == "image_zoom_in_tool"
            bb = maybe_resize_bbox(*tc["arguments"]["bbox_2d"], img.width, img.height)
            if not bb:
                raise ValueError("ZOOM IN ARGUMENTS ARE INVALID")
            crop = img.crop(bb); images.append(crop); bboxes.append(bb); n_tools += 1
            prompt += ("\n<|im_start|>user\n<tool_response><|vision_start|><|image_pad|><|vision_end|>"
                       + USER_SUFFIX + "</tool_response><|im_end|>\n<|im_start|>assistant\n")
        except Exception as e:
            prompt += f"\n<|im_start|>user\nError: {e}<|im_end|>\n<|im_start|>assistant\n"
    return DEAnswer(None, n_tools, bboxes, transcript)
