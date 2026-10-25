"""VisionThink (Yang et al., NeurIPS 2025; github.com/dvlab-research/VisionThink, Apache-2.0) on one PIL image.
Checkpoint Senqiao/VisionThink-Efficient (Qwen2.5-VL-7B based, RL-trained to start from a 2x-downsampled image and call
`resize_image` to request the original resolution). Re-implements the single-sample path of the repo's eval wrapper
scripts/vllm_tool.py (`generate_until`, prompt=tool_call, enable_tool_call=True, downsample_image=True, max_generation_round=2,
max_images=2) with HF transformers generate instead of vLLM: system prompt TOOL_CALL_SYSTEM_PROMPT, user prompt template with
"<image>\\n"+question, image = LANCZOS half-resolution; round 0 generate; if a <tool_call> is present and the JSON is
{"name":"resize_image","arguments":{"action":"resize"}} then the ORIGINAL image is appended with the repo's tool-response
message + TOOL_CALL_MULTI_TRUN_PROMPT, and a second (final) round is generated. Answer = text between <answer></answer>
(lmms-eval post-processing suggested in the README). Greedy (temperature 0 default), max 8192 new tokens per round.
Deviations: HF generate + sdpa instead of vLLM; the repo's token-id filter (ids>151664) / last-token-replacement hack is not needed.
Matched controls from the same checkpoint (`tools=False`, official `raw_prompt` system prompt, one round): downsampled image
(`downsample=True`, = never allowed to request full resolution) and original image (`downsample=False`).
Run ONLY in .venv_visionthink."""
from __future__ import annotations
import json, re, sys
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "vendor_visionthink"))
import vt_prompts as P
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Senqiao/VisionThink-Efficient"
_state = {}

def load():
    if not _state:
        proc = AutoProcessor.from_pretrained(MODEL_ID)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
        _state.update(proc=proc, model=model)
    return _state

def _encode(img, downsample):   # vllm_tool.VLLM_TOOL.encode_image
    img = img.convert("RGB").copy(); w, h = img.size
    if downsample:
        img = img.resize((w // 2, h // 2), Image.Resampling.LANCZOS)
    w, h = img.size
    if w < 28 or h < 28:
        sc = max(28 / w, 28 / h); img = img.resize((int(w * sc), int(h * sc)), Image.Resampling.LANCZOS)
    return img

@dataclass
class VTAnswer:
    answer: str
    n_tool_calls: int            # 1 = requested full resolution
    requested_full_res: bool
    round0_text: str = ""
    final_text: str = ""
    round0_answer: str | None = None
    tool_error: str | None = None

def _ans(t):
    return t.split("</answer>")[0].split("<answer>")[-1].strip() if "<answer>" in t else None

@torch.inference_mode()
def ask(img: Image.Image, question: str, max_new_tokens: int = 8192, max_rounds: int = 2, tools: bool = True, downsample: bool = True) -> VTAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    small, orig = _encode(img, downsample), _encode(img, False)
    if not tools: max_rounds = 1      # control: official `raw_prompt` (plain system prompt, no tool defined), single round
    chat = [dict(role="system", content=P.TOOL_CALL_SYSTEM_PROMPT if tools else "You are a helpful assistant."),
            dict(role="user", content=P.PROMPT_TEMPLATE.format(Question="<image>\n" + question))]
    text = proc.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
    text = text.replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    images = [small]; n_calls = 0; err = None; r0 = None; resp = ""
    for rnd in range(max_rounds):
        inputs = proc(text=[text], images=images, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True)
        resp = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        raw = proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=False)[0]
        if rnd == 0: r0 = resp
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", resp, re.DOTALL)
        if not calls or len(images) >= 2 and rnd > 0:
            break
        if len(images) >= 2:    # max_images reached (official: drop trajectory from further generation)
            break
        text = text + raw.replace("<|im_end|>", "") + "<|im_end|>"  # official: response ids (ending in <|im_end|>) directly followed by the tool message
        try:
            objs = []
            for c in calls:
                objs.extend(json.loads(j) for j in re.compile(r"\{.*?\}\}").findall(c))
            for o in objs:
                assert o["arguments"]["action"] in ["resize"], f"Unknown Tool Type: {o['arguments']['action']}. Available function tools are: `resize`"
                assert len(objs) == 1, "You should only call function `resize` once per function call."
            ok = True
        except Exception as e:
            ok, err = False, str(e)
        if ok:
            n_calls += 1
            text += "<|im_start|>user\n<tool_response>\nThe resized image is shown below:\n<|vision_start|><|image_pad|><|vision_end|>\n</tool_response>\n" + P.TOOL_CALL_MULTI_TRUN_PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
            images = images + [orig]
        else:
            text += "<|im_start|>user\n" + err + P.ERROR_INFO_MULTI_TURN_PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
    a = _ans(resp)
    return VTAnswer(answer=a if a is not None else resp, n_tool_calls=n_calls, requested_full_res=n_calls > 0,
                    round0_text=r0, final_text=resp, round0_answer=_ans(r0) if r0 else None, tool_error=err)
