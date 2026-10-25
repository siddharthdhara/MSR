"""Adaptive Chain-of-Focus (Zhang et al., arXiv 2505.15436; github.com/xtong-zhang/Chain-of-Focus @431ff0d) inference on a single
PIL image. Checkpoint xintongzhang/CoF-rl-model-7b (Qwen2.5-VL-7B-Instruct based, SFT + RL; HF model card declares no license).
The official eval (eval/vstar/vllm_inference.py, vendored verbatim in vendor_cof/, git-ignored: upstream has no LICENSE for its own code)
runs a multi-turn loop with vLLM: system prompt + question + USER_PROMPT; while the reply contains <tool_call>, parse the bbox,
enlarge by 1.5x, crop the (smart-resized) image, upscale 2x, append assistant text + new user turn [crop image + USER_PROMPT];
max 6 iterations; otherwise the reply is the answer. This runner re-implements exactly that loop with HF generate
(greedy, max_new_tokens=512) and imports the official helper functions (resize_image, find_absolute_bboxes, do_crop) from the vendored file
(vllm / vllm-only imports are stubbed). Runs in .venv_cof (torch 2.7.1+cu128, transformers 4.51.3, sdpa attention).
"""
from __future__ import annotations
import re, sys, types
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image

MODEL_ID = "xintongzhang/CoF-rl-model-7b"
VEND = Path(__file__).resolve().parent / "vendor_cof"
_s = {}

def _official():
    # vllm is not installed in .venv_cof (no sm_120 build needed); the vendored module only uses it in load_7b_model / SamplingParams.
    if "vllm" not in sys.modules:
        m = types.ModuleType("vllm")
        m.LLM = m.EngineArgs = m.SamplingParams = object
        sys.modules["vllm"] = m
    sys.path.insert(0, str(VEND))
    import vllm_inference as O
    return O

def load():
    if not _s:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        _s["O"] = _official()
        _s["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _s["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0").eval()
    return _s

@dataclass
class CoFAnswer:
    answer: str | None          # content of <answer>...</answer> (or the raw final reply if no tags)
    raw_final: str
    n_tool_calls: int
    bboxes: list = field(default_factory=list)
    transcript: str = ""
    hit_max_iter: bool = False

@torch.inference_mode()
def ask(pil_image: Image.Image, question: str, enlarge_factor: float = 1.5, scaleup_factor: float = 2, min_resolution: int = 112,
        max_iterations: int = 6, max_new_tokens: int = 512) -> CoFAnswer:
    s = load(); O, proc, model = s["O"], s["proc"], s["model"]
    min_pixels = min_resolution ** 2
    resized = O.resize_image(pil_image.convert("RGB"), min_pixels=min_pixels)
    user_text = f"Question: {question}{O.USER_PROMPT}"
    msgs = [{"role": "system", "content": [{"type": "text", "text": O.SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]}]
    images, bboxes, transcript, ans, raw, n_tools = [resized], [], "", None, "", 0
    hit_max = True
    for it in range(max_iterations):
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[prompt], images=images, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        transcript += gen + "\n---\n"
        if "<tool_call>" in gen:
            bb = O.find_absolute_bboxes(gen, resized, enlarge_factor)  # for logging; do_crop recomputes the same value
            crop = O.do_crop(resized, gen, scaleup_factor=scaleup_factor, enlarge_factor=enlarge_factor, min_pixels=min_pixels)
            bboxes.append(bb); n_tools += 1; images.append(crop)
            msgs += [{"role": "assistant", "content": [{"type": "text", "text": gen}]},
                     {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": O.USER_PROMPT}]}]
        else:
            raw = gen; hit_max = False
            m = re.findall(r"<answer>(.*?)</answer>", gen, re.DOTALL)
            ans = m[-1].strip() if m else gen.strip()
            break
    return CoFAnswer(ans, raw, n_tools, bboxes, transcript, hit_max)
