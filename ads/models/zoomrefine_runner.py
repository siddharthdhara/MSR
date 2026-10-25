"""Zoom-Refine (Yu et al., arXiv 2506.01663; github.com/xavier-yu114/Zoom-Refine, Apache-2.0) on a single PIL image.

Training-free, two-step flow copied from the repo's zoomrefine/ZoomRefine_Base.py (vendored in ads/models/vendor_zoomrefine):
 1. Localized Zoom: InternVL3 sees the (dynamic-tiled) image + question, answers and predicts a normalised bbox of the
    task-relevant region (official prompt, max_num_patches=12);
 2. Self-Refinement: the bbox is padded by 0.1, cropped from the original image, and fed back (same chat history) together
    with the original image; the model outputs "Rechecked Answer". Final answer = Rechecked Answer if present else stage-1 Answer
    (this is how the repo's zoomrefine_acc.py combines them). direct_answer = stage-1 answer (no zoom) = matched control.
Backbone OpenGVLab/InternVL3-8B (remote code, README's 8B option). Runs ONLY in .venv_zoomrefine; no flash-attn (use_flash_attn=False).
Local changes: ads/models/vendor_zoomrefine/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import io, os, re, sys, tempfile
from dataclasses import dataclass
from pathlib import Path
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_zoomrefine"
sys.path.insert(0, str(VEND))
MODEL_ID = "OpenGVLab/InternVL3-8B"
MAX_NEW_TOKENS, MAX_NUM_PATCHES, PADDING = 1024, 12, 0.1   # official values
_s = {}


def load():
    if _s:
        return _s
    import torch
    import zoomrefine_core as Z
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                      use_flash_attn=False, trust_remote_code=True).eval().to("cuda")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, use_fast=False)
    _s.update(Z=Z, model=model, tok=tok, gen=dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False))
    return _s


def _parse(text: str, rechecked: bool):
    """Free-form analogue of the repo's extract_letter_choice / parse_rechecked_answer (those only accept A-E)."""
    if not text:
        return None
    head = r"(?:\*{2})?" + (r"Rechecked Answer" if rechecked else r"(?<!Rechecked )Answer") + r"(?:\*{2})?\s*[:：]\s*(?:\*{2})?\s*[\(\[]?\s*"
    m = re.findall(head + r"([A-Za-z][A-Za-z \-]*?)\s*[\)\]]?(?:\*{2})?\s*(?:$|[\.\n,;])", text, re.IGNORECASE | re.MULTILINE)
    return m[-1].strip() if m else None


@dataclass
class ZRAnswer:
    answer: str
    direct_answer: str
    n_tool_calls: int
    bbox_norm: list | None
    bbox_expanded: list | None
    stage1: str
    stage2: str | None


def ask(pil_image: Image.Image, question: str) -> ZRAnswer:
    import torch
    s = load(); Z, model, tok, gen = s["Z"], s["model"], s["tok"], s["gen"]
    img = pil_image.convert("RGB"); W, H = img.size
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "img.png"); img.save(path)
        pv1 = Z.load_image(path, input_size=model.config.force_image_size if hasattr(model.config, "force_image_size") else 448,
                           max_num=MAX_NUM_PATCHES).to(torch.bfloat16).cuda()
        with torch.no_grad():
            r1, hist = model.chat(tok, pixel_values=pv1, question=Z.prompts["user_template_1"].format(question=question),
                                  history=None, generation_config=gen, return_history=True)
        a1, bbox = _parse(r1, False), Z.parse_bbox(r1)
        a2 = r2 = bexp = None; calls = 0
        if bbox is not None:
            bexp = Z.expand_bbox(bbox, padding=PADDING) or bbox
            cb = Z.crop_image_from_bbox(path, bexp, W, H)
            if cb is None:
                raise ValueError("crop failed")
            pv2 = Z.load_image(io.BytesIO(cb), input_size=pv1.shape[-1], max_num=MAX_NUM_PATCHES).to(torch.bfloat16).cuda()
            with torch.no_grad():
                r2 = model.chat(tok, pixel_values=torch.cat((pv1, pv2), 0), question=Z.prompts["user_template_follow_up"].format(question=question),
                                history=hist, generation_config=gen, num_patches_list=[pv1.size(0), pv2.size(0)])
            a2 = _parse(r2, True); calls = 1
    torch.cuda.empty_cache()
    return ZRAnswer(a2 or a1 or "", a1 or "", calls, bbox, bexp, r1, r2)
