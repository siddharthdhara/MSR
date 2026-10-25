"""Q-Zoom (Shi et al., 2026; github.com/YuHengSSS/Q-Zoom, Apache-2.0) on one PIL image, Qwen2.5-VL-3B checkpoint
(YuhengSSS/Q-Zoom-Qwen2.5VL-3B, a fine-tuned Qwen2.5-VL-3B: same base family/size as our direct baseline).
Re-implements the single-image path of the repo's lmms-eval wrapper (lmms-eval/lmms_eval/models/simple/qwen2_5_vl.py):
processor with min/max pixels, [system, user[image,text]] chat, `inputs.data['src_images']`/`['processor']`, model.generate with
two_stage_roi flags on the custom `qwen_src` model (vendored, Apache-2.0). Settings = the repo's V*Bench/HR "Tab2" regime:
min_tokens=512, max_tokens=4096, roi_conf_thresh=0.03 (V*), high_res_thresh=0.02. Run ONLY in .venv_qz (transformers 4.51.3).
Deviation: attn_implementation="sdpa" (repo scripts use flash_attention_2; flash-attn not installed).
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor_qzoom"))
from transformers import AutoProcessor
from qwen_src.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

MODEL_ID = "YuhengSSS/Q-Zoom-Qwen2.5VL-3B"
BASE_PROC = "Qwen/Qwen2.5-VL-3B-Instruct"  # the repo wrapper loads the processor/chat template from the BASE model, not the Q-Zoom ckpt
PATCH = 28
MIN_PIXELS, MAX_PIXELS = 512 * PATCH * PATCH, 4096 * PATCH * PATCH
ROI_CONF, HIGH_RES = 0.03, 0.02
SYSTEM = "You are a helpful assistant."
_s = {}

def load(two_stage_roi: bool = True):
    if "model" not in _s:
        _s["proc"] = AutoProcessor.from_pretrained(BASE_PROC, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS, use_fast=True, padding_side="left")
        m = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa").eval()
        _s["model"] = m
    m = _s["model"].model
    m.enable_twig = two_stage_roi; m.roi_enable2stage = two_stage_roi; m.two_stage_vanilla = two_stage_roi; m.is_debug = False
    if two_stage_roi:
        m.roi_conf_thresh = ROI_CONF; m.high_res_thresh = HIGH_RES
    return _s

@torch.inference_mode()
def ask(img: Image.Image, question: str, two_stage_roi: bool = True, max_new_tokens: int = 256) -> str:
    s = load(two_stage_roi); proc, model = s["proc"], s["model"]
    img = img.convert("RGB")
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": question}]}]]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    image_inputs, video_inputs = process_vision_info(msgs)
    inputs = proc(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs.data["src_images"] = [img]; inputs.data["processor"] = proc
    inputs = inputs.to("cuda")
    out = model.generate(**inputs, eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id,
                         do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return proc.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
