"""ActiveScope (Wang et al., ICML 2026) runner on Qwen3-VL-4B-Instruct.

Official release layout: github.com/jasmine-ww/ActiveScope (stage1 = Semantic Anchor
Localization + Interference-Suppressed Refinement via MLLM attention; stage2 = ZoomEye-based
region-aware answering). The release is benchmark-file driven (V*/HR-Bench annotation JSONs), so
instead of faking a benchmark directory we call its own per-image functions in-process:
  stage1: qwen2_5_methods.target_iterate_attention_qwen2_5(image, prompt, general_prompt, model,
          processor, max_iters)  -> {"bboxes": {target: [bbox,...]}, ...}   (the same call
          run_localization.localize() makes for qwen3)
  stage2: ZoomModelQwenVL.free_form_using_bbox(image, question, bboxes)      (the same call
          perform_zoom_eye.answer_with_predicted_bboxes() makes for free-form questions)
The "direct" baseline on the SAME backbone is free_form_using_bbox(image, question, []).

LICENSING: upstream has no LICENSE file (checked 2026-10-24) so the source is kept in
ads/models/vendor_activescope/ (git-ignored, not redistributed). Re-clone to reproduce.
Backbone note: the release targets Qwen3-VL (V*) / InternVL2.5-4B (HR-Bench), NOT Qwen2.5-VL, so
this comparison uses Qwen3-VL-4B-Instruct for BOTH ActiveScope and its matched direct baseline.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

VENDOR = Path(__file__).resolve().parent / "vendor_activescope"
sys.path.insert(0, str(VENDOR / "stage1"))
sys.path.insert(0, str(VENDOR / "stage2"))

import types  # noqa: E402
# stage1/utils.py imports decord (video decoding) at module level; we only use still images and
# decord has no py3.12 wheel, so provide an inert stub (never called for image inputs).
if "decord" not in sys.modules:
    import importlib.machinery as _im
    _d = types.ModuleType("decord"); _d.VideoReader = None; _d.cpu = None
    _d.__spec__ = _im.ModuleSpec("decord", None)
    sys.modules["decord"] = _d

import glob  # noqa: E402
import os  # noqa: E402

_SNAP = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/*"))
MODEL_PATH = _SNAP[0] if _SNAP else "Qwen/Qwen3-VL-4B-Instruct"
GENERAL_QUESTION = "Write a general description of the image."

_state = {}


def load():
    if "zoom" in _state:
        return _state
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from qwen3_new import apply_qwen3vl_attention_hooks
    from ZoomEye.zoom_model_qwenvl import ZoomModelQwenVL

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="cuda:0")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    apply_qwen3vl_attention_hooks(model)
    zoom = ZoomModelQwenVL(model_path=MODEL_PATH, device="cuda:0", torch_dtype=torch.bfloat16,
                           patch_scale=1.2, model=model, processor=processor)
    _state.update(model=model, processor=processor, zoom=zoom)
    return _state


@dataclass
class ASAnswer:
    answer: str
    bboxes: list
    targets: list


@torch.no_grad()
def ask_direct(img: Image.Image, question: str) -> str:
    s = load()
    return s["zoom"].free_form_using_bbox(img, question, [])


def ask_activescope(img: Image.Image, question: str, image_path: str = "") -> ASAnswer:
    from qwen2_5_methods import target_iterate_attention_qwen2_5
    s = load()
    prompt = f"{question} Answer the question using a single word or phrase."
    general = f"{GENERAL_QUESTION} Answer the question using a single word or phrase."
    res = target_iterate_attention_qwen2_5(img, prompt, general, s["model"], s["processor"],
                                           max_iters=5, image_path=image_path)
    # target_iterate_attention_qwen2_5 returns {target: (best_bbox, bbox_history)}; run_localization
    # stores this under item["bboxes"] and perform_zoom_eye takes value[0] (the best bbox) per target.
    bboxes = [list(v[0]) for v in res.values() if v]
    with torch.no_grad():
        ans = s["zoom"].free_form_using_bbox(img, question, bboxes)
    return ASAnswer(answer=ans, bboxes=bboxes, targets=list(res.keys()))
