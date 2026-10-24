"""ZoomEye baseline runner (HANDOFF.md: get one more real published active-
vision method running against the benchmark). ZoomEye (EMNLP 2025,
Shen et al., https://github.com/om-ai-lab/ZoomEye) is a training-free,
tree-structured image-exploration method; its Qwen2.5-VL integration is
vendored into ads/models/vendor_zoomeye/ (3 small, self-contained files:
tree.py, utils.py, zoom_model_qwenvl.py, plus the driver zoom_eye.py and
the unused LLaVA/InternVL model classes, which are imported transitively
by zoom_eye.py but never instantiated here).

LICENSING NOTE: as of 2026-10-24, github.com/om-ai-lab/ZoomEye has no
declared LICENSE file, so we do not have clear redistribution rights for
its source. ads/models/vendor_zoomeye/ is therefore git-ignored in this
repository (NOT committed/redistributed) -- it exists only on this
machine for this session's reproducibility. To reproduce
scripts/zoomeye_baseline.py's results elsewhere, re-clone
github.com/om-ai-lab/ZoomEye yourself and vendor the same 6 files, or
obtain explicit permission from the authors before redistributing.

Two local patches to the vendored code, both documented inline in the
vendored files: (1) import paths rewritten from `ZoomEye.X` to
`ads.models.vendor_zoomeye.X` so it lives inside this project's namespace
instead of requiring `pip install -e .` of the full upstream package
(which pins torch==2.6.0/torchvision==0.21.0, conflicting with this
project's already-working torch 2.7.0 environment); (2) the hardcoded
`attn_implementation="flash_attention_2"` in zoom_model_qwenvl.py changed
to `"sdpa"`, since `flash-attn` is not installed and building it from
source was judged too time-risky for this session's deadline -- `sdpa` is
a standard, always-available PyTorch attention backend and every other
model in this project (Qwen2.5-VL, SAM3, LLaVA-OneVision) already runs
without flash-attn.

Uses the actual local HF cache snapshot directory for Qwen2.5-VL-3B-Instruct
(ZoomEye's demo.py reads `config.json` directly from `model_path`, so a bare
HF repo ID string does not work without a local directory).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from ads.models.vendor_zoomeye.zoom_model_qwenvl import ZoomModelQwenVL
from ads.models.vendor_zoomeye.zoom_eye import get_zoom_eye_response

VENDOR_DIR = Path(__file__).resolve().parent / "vendor_zoomeye"
IC_EXAMPLES_PATH = VENDOR_DIR / "vstar.json"

# Local HF cache snapshot directory (not a bare repo ID -- see module docstring).
QWEN_SNAPSHOT_DIR = (
    Path.home() / ".cache" / "huggingface" / "hub"
    / "models--Qwen--Qwen2.5-VL-3B-Instruct" / "snapshots"
    / "66285546d2b821cf421d4f5eb2576359d3770cd3"
)

_zoom_model = None
_ic_examples = None


def load():
    global _zoom_model, _ic_examples
    if _zoom_model is None:
        if not (QWEN_SNAPSHOT_DIR / "config.json").exists():
            raise FileNotFoundError(
                f"Expected a local Qwen2.5-VL-3B-Instruct snapshot at {QWEN_SNAPSHOT_DIR}; "
                "update QWEN_SNAPSHOT_DIR if the cache layout differs."
            )
        _zoom_model = ZoomModelQwenVL(
            model_path=str(QWEN_SNAPSHOT_DIR), device="cuda:0",
            torch_dtype=torch.bfloat16, patch_scale=1.2,
        )
    if _ic_examples is None:
        import json
        _ic_examples = json.load(open(IC_EXAMPLES_PATH))
    return _zoom_model, _ic_examples


def pop_limit_func(max_depth):
    return max_depth * 3


SEARCH_KWARGS = {
    "pop_limit": pop_limit_func,
    "threshold_descrease": [0.1, 0.1, 0.2],
    "answering_confidence_threshold_lower": 0,
    "answering_confidence_threshold_upper": 0.6,
    "visual_cue_threshold": 0.6,
}

# ZoomEye's original demo used this template for V*Bench-style "find and describe"
# questions. Our benchmark's questions are already in final relational-question form
# ("What color is the leftmost object...") rather than requiring a decomposed-object
# template; we pass the SAME question through unchanged where ZoomEye needs a
# decomposition template, matching the simplest documented usage path (demo.py).
DECOMPOSED_QUESTION_TEMPLATE = "What is the appearance of the {}?"


@dataclass
class ZoomEyeAnswer:
    question: str
    raw_output: str
    num_zoom_in: list
    num_zoom_out: list
    num_pop: list


def ask(img: Image.Image, question: str, tmp_dir: Path) -> ZoomEyeAnswer:
    """ZoomEye's pipeline reads the image from a file path (annotation['input_image']),
    not a PIL object directly, so we write it to a temp file first."""
    zoom_model, ic_examples = load()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    img_path = tmp_dir / "frame.png"
    img.save(img_path)

    annotation = {"input_image": str(img_path), "question": question}
    response = get_zoom_eye_response(
        zoom_model=zoom_model,
        annotation=annotation,
        ic_examples=ic_examples,
        decomposed_question_template=DECOMPOSED_QUESTION_TEMPLATE,
        mode="eval",
        **SEARCH_KWARGS,
    )
    return ZoomEyeAnswer(
        question=question,
        raw_output=response["text"],
        num_zoom_in=annotation.get("num_zoom_in", []),
        num_zoom_out=annotation.get("num_zoom_out", []),
        num_pop=annotation.get("num_pop", []),
    )
