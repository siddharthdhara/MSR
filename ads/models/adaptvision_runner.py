"""AdaptVision-7B (Lin et al., CVPR 2026; github.com/AdaptVision/AdaptVision, Apache-2.0) on one PIL image.

Re-implements the repo's own evaluation loop (scripts/vllm_adaptvision.py, class VLLM_AdaptVision.generate_until)
with HF generation instead of vLLM: the model sees a 2x-DOWNSAMPLED global view, may call `request_local_region`
(bbox_2d in the downsampled view's pixel coordinates), the bbox is scaled x2, validated by check_bbox_format,
and the crop is taken from the FULL-resolution image and appended as a tool-response image; max 2 generation
rounds (repo default max_generation_round=2). Prompts/system prompt/tool-response strings are copied from that file.
Deviations: HF greedy generation (repo: vLLM, temperature 0); the repo's class defaults downsample_image=False but its
README describes reasoning over a downsampled global image first, so downsample_image=True, ds_factor=2 is used.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
import torch
from PIL import Image
from qwen_vl_utils import smart_resize
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "AdaptVision/AdaptVision-7B"
DS = 2
SYSTEM = """You are a helpful assistant.

# Tools
You may call the function tool shown below to assist with the user query.

You are provided with the function signature within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name_for_human": "request_local_region", "name": "request_local_region", "description": "Request a high-resolution local region of the current image and zoom in", "parameters": {"properties": {"bbox_2d": {"type": "array", "items":{"type":"integer"}, "minItems":4, "maxItems":4, "description": "The bounding box of the region to crop, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner of the target region and (x2, y2) is the bottom-right corner of the target region. The bounding box should be in the absolute pixel coordinates of the current image."}}, "required": ["bbox_2d"], "type": "object"}, "args_format": "Format the arguments as a JSON object."}}
</tools>
For each function call, return a json object with the function name and the corresponding argument within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
"""
TEMPLATE = ("Answer the question based on the image provided. You must conduct reasoning within <think> and </think> first in each of your reasoning steps. You may call ONE function tool per step to help you better solve the problem. Place the function tool within <tool_call> and </tool_call> at the end of each step to perform a function call. You should continue your reasoning process within <think> and </think> based on the content returned by the function tool. Once you confirm your final answer, place the final answer inside <answer> and </answer>. For mathematical or multiple-choice problem, wrap the answer value or choice with \\boxed{{}}. Here is the image and question:\n{Question}")
MULTI_TURN = "Please carefully analyze the content returned from the request_local_region tool in combination with the original question and image from the user, continue your reasoning process inside <think> and </think> and then write your final answer inside <answer> and </answer>."
ERROR_TURN = "Please analyze the error information obtained from the function tool and adjust your response. Countinue your reasoning process inside <think> and </think>."
_s = {}

def load():
    if not _s:
        _s["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _s["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    return _s

def _enc(img, downsample):
    img = img.copy()
    if downsample:
        img = img.resize((img.width // DS, img.height // DS), Image.Resampling.LANCZOS)
    if img.width < 28 or img.height < 28:
        sc = max(28 / img.width, 28 / img.height); img = img.resize((int(img.width * sc), int(img.height * sc)), Image.Resampling.LANCZOS)
    h, w = smart_resize(height=img.height, width=img.width, factor=28, min_pixels=4 * 28 * 28, max_pixels=2048 * 2048)
    return img.resize((w, h), resample=Image.Resampling.LANCZOS)

def _check(b, w, h, MAX_RATIO=200):
    if not isinstance(b, list) or len(b) != 4 or not all(isinstance(c, (int, float)) for c in b): return False
    x0, y0, x1, y1 = b
    if not (0 <= x0 < w and 0 <= y0 < h and 0 < x1 <= w and 0 < y1 <= h) or x1 <= x0 or y1 <= y0: return False
    return max(y1 - y0, x1 - x0) / min(y1 - y0, x1 - x0) <= MAX_RATIO

def _bbox(resp, image_input):
    W, H = image_input.size
    m = re.search(r"<tool_call>(.*?)</tool_call>", resp, re.DOTALL)
    if not m: return None
    try:
        d = json.loads(m.group(1).strip()); b = d["arguments"]["bbox_2d"]; assert len(b) == 4
    except Exception: return None
    sc = [max(0, min(int(b[0] * DS), W * DS)), max(0, min(int(b[1] * DS), H * DS)), max(0, min(int(b[2] * DS), W * DS)), max(0, min(int(b[3] * DS), H * DS))]
    return sc if _check(sc, W * DS, H * DS) else None

@dataclass
class AVAnswer:
    answer: str | None
    n_tool_calls: int
    bboxes: list = field(default_factory=list)
    transcript: str = ""

@torch.inference_mode()
def ask(pil: Image.Image, question: str, max_rounds: int = 2, max_new_tokens: int = 1600) -> AVAnswer:
    s = load(); proc, model = s["proc"], s["model"]
    pil = pil.convert("RGB")
    img, orig = _enc(pil, True), _enc(pil, False)
    chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TEMPLATE.format(Question="<image>\n" + question)}]
    prompt = proc.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False).replace("<image>", "<|vision_start|><|image_pad|><|vision_end|>")
    images, bboxes, tr = [img], [], ""
    for rnd in range(max_rounds):
        inp = proc(text=[prompt], images=images, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        gen = proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        tr += gen + "\n---\n"
        prompt += gen + "<|im_end|>"  # repo concatenates tokens directly (no newline) after the forced <|im_end|>
        if not re.findall(r"<tool_call>(.*?)</tool_call>", gen, re.DOTALL):
            break
        if rnd == max_rounds - 1:
            break  # repo loop ends after max_generation_round rounds; a final tool call is not executed
        bb = _bbox(gen, img)
        if bb:
            crop = orig.crop(bb); h, w = smart_resize(height=crop.height, width=crop.width, factor=28, min_pixels=4 * 28 * 28, max_pixels=3840 * 3840)
            crop = crop.resize((w, h), Image.Resampling.LANCZOS) if (w, h) != crop.size else crop
            images.append(crop); bboxes.append(bb)
            prompt += "<|im_start|>user\n<tool_response>\nThe cropped region of the image is shown below:\n<|vision_start|><|image_pad|><|vision_end|>\n</tool_response>\n" + MULTI_TURN + "<|im_end|>\n<|im_start|>assistant\n"
        else:
            prompt += "<|im_start|>user\nError: Failed to parse bbox from response" + ERROR_TURN + "<|im_end|>\n<|im_start|>assistant\n"
    ans = re.findall(r"<answer>(.*?)</answer>", tr, re.DOTALL)
    return AVAnswer(ans[-1].strip() if ans else None, len(bboxes), bboxes, tr)
