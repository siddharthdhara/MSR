"""Mini-o3 (Lai et al., 2025, arXiv 2509.07969; github.com/Mini-o3/Mini-o3, Apache-2.0) on one PIL image.
Checkpoint: Mini-o3/Mini-o3-7B-v1 (the RL model the README's demo command uses; Qwen2.5-VL-7B based). Run ONLY in .venv_minio3.

The official inference path is the verl multi-turn vLLM rollout (docs/mini_o3_demo.md -> verl/workers/rollout/vllm_rollout/
vllm_async_engine.py::_async_rollout_a_request). We re-implement that loop with plain transformers generation and the repo's own
prompts / crop / process_image code (vendor_minio3/). Official demo/eval settings used: system prompt `tool_crop`, user turn = "<image>\\n"+question,
greedy decoding (val_do_sample=False), stop string "</grounding>", val_max_generation_round=12, val_limit_mm_per_prompt image=12,
use_relative_coordinates=True (crop is taken from the ORIGINAL image), crop resize=1, dataset max/min_pixels=2000000/40000 for the first image,
rollout max/min_pixels=12845056/3136 for observation images, max_response_length=8192 per turn, max_total_response_length=32768 (exceed when ctx>=30768).
Prompt for later turns = TOOL_CALL_CROP_MULTI_TRUN_PROMPT (async engine path). Answer = text inside the last <answer>...</answer>.
Deviations: HF generate (sdpa attention, bf16) instead of vLLM; the running conversation is kept as TEXT and re-tokenised each turn
(official appends token ids); HF stop_strings may keep up to one extra token after '</grounding>'.
`direct_answer` (matched control, same checkpoint): plain Qwen chat, no tool system prompt, question only, greedy.
"""
from __future__ import annotations
import re, sys
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor_minio3"))
from constants import TOOL_CROP_SYSTEM_PROMPT, TOOL_CALL_CROP_MULTI_TRUN_PROMPT, ERROR_INFO_MULTI_TURN_PROMPT
from function_tools import crop_image, prepare_grounding_inputs_multi_turn
from process_image import process_image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Mini-o3/Mini-o3-7B-v1"
MAX_ROUNDS, MAX_IMAGES, MAX_RESPONSE, MAX_TOTAL = 12, 12, 8192, 32768
FIRST_MAX_PIX, FIRST_MIN_PIX = 2000000, 40000
OBS_MAX_PIX, OBS_MIN_PIX = 12845056, 3136
_s: dict = {}

def load():
    if not _s:
        _s["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _s["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
    return _s

@dataclass
class M3Answer:
    answer: str
    answer_found: bool
    n_tool_calls: int            # successful crops
    n_grounding_attempts: int
    bboxes: list = field(default_factory=list)   # [(source, [x0,y0,x1,y1] absolute px in source image)]
    responses: list = field(default_factory=list)
    exceed: bool = False
    void: bool = False
    direct_answer: str = ""
    crops: list = field(default_factory=list)    # PIL observation images (not serialised)

def _gen(model, proc, text, images, max_new_tokens, stop=True):
    inputs = proc(text=[text], images=images or None, padding=True, return_tensors="pt").to(model.device)
    kw = dict(do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=proc.tokenizer.pad_token_id,
              temperature=None, top_p=None, top_k=None)
    if stop: kw.update(stop_strings=["</grounding>"], tokenizer=proc.tokenizer)
    out = model.generate(**inputs, **kw)
    ids = out[0, inputs.input_ids.shape[1]:]
    hit_eos = bool(ids.numel()) and int(ids[-1]) in (151645, 151643)
    return proc.tokenizer.decode(ids, skip_special_tokens=True), hit_eos, int(inputs.input_ids.shape[1]), int(ids.numel())

@torch.inference_mode()
def ask(img: Image.Image, question: str, with_direct: bool = True) -> M3Answer:
    s = load(); proc, model = s["proc"], s["model"]
    original = img.convert("RGB")
    first = process_image(original, max_pixels=FIRST_MAX_PIX, min_pixels=FIRST_MIN_PIX)
    obs = [original]; used_images = [first]; crops = []
    text = (f"<|im_start|>system\n{TOOL_CROP_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
            f"<|vision_start|><|image_pad|><|vision_end|>\n{question}<|im_end|>\n<|im_start|>assistant\n")
    r = M3Answer("", False, 0, 0)
    pat = re.compile(r"<grounding>(.*?)</grounding>", re.DOTALL)
    last = ""
    for it in range(MAX_ROUNDS):
        seg, hit_eos, ctx, _ = _gen(model, proc, text, used_images, MAX_RESPONSE)
        last = seg; r.responses.append(seg); text += seg
        if pat.findall(seg):
            r.n_grounding_attempts += 1
            if len(used_images) >= MAX_IMAGES or it == MAX_ROUNDS - 1 or ctx >= MAX_TOTAL - 2000:
                r.exceed = True; break
            err = None
            try:
                m = re.match(r".*<grounding>{\"bbox_2d\": (.*),.*\"source\": [\',\"](.*)[\',\"]}</grounding>", seg, re.DOTALL)
                bbox, source = m.group(1), m.group(2)
                _, (src_img, bb) = prepare_grounding_inputs_multi_turn([{"bbox_2d": eval(bbox), "source": source}], obs,
                                                                       [im.size for im in used_images], use_relative_coordinates=True)
                crop = crop_image(src_img, bb, used_images[0].size, resize=1)
            except Exception as e:
                err = f"ERROR occurs during grounding. Error Information: {e}.\n"
            if err is None:
                obs.append(crop); r.n_tool_calls += 1; r.bboxes.append((source, bb)); crops.append(crop)
                used_images.append(process_image(crop, max_pixels=OBS_MAX_PIX, min_pixels=OBS_MIN_PIX))
                text += ("<|im_end|>\n<|im_start|>user\n" + TOOL_CALL_CROP_MULTI_TRUN_PROMPT.format(action_turn=it, observation_turn=it + 1)
                         + "<|im_end|>\n<|im_start|>assistant\n")
            else:
                text += "<|im_end|>\n<|im_start|>user\n" + err + ERROR_INFO_MULTI_TURN_PROMPT + "<|im_end|>\n<|im_start|>assistant\n"
        else:
            if re.match(r".*<answer>.*</answer>$", seg, re.DOTALL) is None:
                r.void = True
            break
    m = re.findall(r"<answer>(.*?)</answer>", last, re.DOTALL)
    if m: r.answer, r.answer_found = m[-1].strip(), True
    r.crops = crops
    if with_direct:
        t = (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
             f"<|vision_start|><|image_pad|><|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n")
        r.direct_answer = _gen(model, proc, t, [first], 64, stop=False)[0].strip()
    return r
