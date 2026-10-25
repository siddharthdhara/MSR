"""HiDe (Liu et al., ICML 2026, arXiv 2510.00054; github.com/Tennine2077/HiDe, LICENSE file = MIT) on a single PIL image.

Training-free; backbone Qwen/Qwen2.5-VL-7B-Instruct. The flow is the repo's own Hide/Qwen2.5 pipeline
(inference.cycle_epoch_infer + once_infer), vendored in ads/models/vendor_hide:
 0. direct answer (matched control, no search),
 1. the VLM extracts entity phrases from the question (official prompt),
 2. Token-wise Attention Decoupling: attention (layer 15) of the question tokens over image tokens -> boxes
    (official default sigma=3, threshold=0.7),
 3. Layout-Preserving Decoupling: the boxed regions are packed into one compact image,
 4. the VLM answers from [original image, compact image, question].
Runs ONLY in .venv_hide (Python 3.11, torch 2.8.0+cu128, transformers 4.57.1, sdpa attention instead of flash-attn).
Local changes: ads/models/vendor_hide/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import os, sys, tempfile
from dataclasses import dataclass, field
from pathlib import Path
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_hide"
sys.path.insert(0, str(VEND))
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_PIXELS = 16384          # official cycle_infer.py default (x 28*28)
SIGMA, THRESH = 3, 0.7      # official defaults
_s = {}


def load():
    if _s:
        return _s
    import torch
    from transformers import AutoProcessor
    import inference as HI
    from modeling_qwen2_5_vl_re_infer import Qwen2_5_VLForConditionalGeneration
    HI.ANSWER_SUFFIX = ""   # question already ends with "Answer with a single color word." (official suffix is MCQ-only)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                                               attn_implementation="sdpa", device_map="cuda:0")
    proc = AutoProcessor.from_pretrained(MODEL_ID, use_fast=True, min_pixels=256 * 28 * 28, max_pixels=MAX_PIXELS * 28 * 28)
    _s.update(HI=HI, model=model, proc=proc)
    return _s


@dataclass
class HideAnswer:
    answer: str
    direct_answer: str
    entities: str = ""
    bboxes: dict = field(default_factory=dict)   # {image_idx: [[x0,y0,x1,y1] normalised, ...]} (merged attention boxes)
    n_crops: int = 0                              # number of compact (layout-preserving) images appended
    n_boxes: int = 0


def ask(pil_image: Image.Image, question: str) -> HideAnswer:
    import torch
    s = load(); HI, model, proc = s["HI"], s["model"], s["proc"]
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "img.png"); pil_image.convert("RGB").save(path)
        img_url = [path]
        messages = [{"role": "user", "content": [{"type": "image", "image": path}]}]
        messages[-1]["content"].append({"type": "text", "text": question + HI.ANSWER_SUFFIX})
        _, _, _, inputs, _ = HI.get_inputs(messages, proc, model)
        direct, _ = HI.messages2out(model, proc, inputs)
        torch.cuda.empty_cache()
        outputs = HI.once_infer(model, proc, {}, messages, img_url, list(img_url), question, [SIGMA], [THRESH])
        ent, out, crop_list, highlight, _, _, _, boxes = outputs[str(SIGMA)][str(THRESH)]
        torch.cuda.empty_cache()
    bb = {int(k): [[float(x) for x in b] for b in v] for k, v in boxes.items()}
    return HideAnswer(out[0], direct[0], ent[0], bb, len(highlight), sum(len(v) for v in bb.values()))
