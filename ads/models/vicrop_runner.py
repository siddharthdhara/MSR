"""ViCrop / 'MLLMs Know Where to Look' (Zhang et al., ICLR 2025; github.com/saccharomycetes/mllms_know @a64c5d5) on a
single PIL image, Qwen2.5-VL path (the repo's `qwen2_5` branch of run.py::vicrop_qa; default checkpoint there is
Qwen/Qwen2.5-VL-3B-Instruct, method rel_att, layer 22, bbox_size 224, max_pixels 256*28*28).
Training-free: (1) relative attention (question attention / generic-caption attention at LLM layer 22, last token -> image tokens),
(2) adaptive sliding-window crop from the attention map, (3) answer with [full image, crop] as two images.
The repo has NO LICENSE file: vendor_vicrop/ (utils.py, qwen2_5_methods.py copied verbatim) and .venv_vicrop are git-ignored.
Runs in .venv_vicrop (torch 2.7.1+cu128, transformers 4.50.x). The qwen branch is copied from run.py (which cannot be
imported without the llava/blip deps); see vendor_vicrop/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass
from pathlib import Path
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_vicrop"
sys.path.insert(0, str(VEND))
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
_s = {}

def load():
    if not _s:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        max_pixels = 256 * 28 * 28
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="eager").to("cuda:0").eval()
        proc = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=max_pixels)
        proc.image_processor.size["longest_edge"] = max_pixels  # as in run.py
        _s.update(model=model, proc=proc)
    return _s

@dataclass
class ViCropAnswer:
    answer: str            # answer given [full image, attention crop]  (the ViCrop output)
    direct_answer: str     # same checkpoint, full image only (matched control)
    bbox: list
    num_img_tokens: int

@torch.no_grad()
def ask(pil_image: Image.Image, question: str) -> ViCropAnswer:
    from utils import bbox_from_att_image_adaptive, encode_base64, prepare_qwen2_5_input
    from qwen2_5_methods import rel_attention_qwen2_5
    s = load(); model, processor = s["model"], s["proc"]
    image = pil_image.convert("RGB"); bbox_size = 224
    general_question = 'Write a general description of the image.'
    prompt = f'{question} Answer the question using a single word or phrase.'
    general_prompt = f'{general_question} Answer the question using a single word or phrase.'
    att_map = rel_attention_qwen2_5(image, prompt, general_prompt, model, processor)
    bbox = bbox_from_att_image_adaptive(att_map, image.size, bbox_size)
    crop_image = image.crop(bbox)
    image_str, crop_str = encode_base64(image), encode_base64(crop_image)

    def gen(content):
        inputs = prepare_qwen2_5_input([{"role": "user", "content": content}], processor).to(model.device, torch.bfloat16)
        ids = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, ids)]
        return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0], int((inputs.input_ids[0] == 151655).sum())
    txt = {"type": "text", "text": prompt}
    im = {"type": "image", "image": f'data:image;base64,{image_str}'}
    cr = {"type": "image", "image": f'data:image;base64,{crop_str}'}
    ori, _ = gen([im, txt])
    multi, ntok = gen([im, cr, txt])
    return ViCropAnswer(multi, ori, [int(v) for v in bbox], ntok)
