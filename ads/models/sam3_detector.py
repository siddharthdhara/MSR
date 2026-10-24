"""Real SAM3 detector baseline (HANDOFF.md: the comparison the TASK_LIST
registry actually specifies, as opposed to the Florence-2 stand-in used while
access was pending -- see ads/models/florence2_detector.py).

facebook/sam3 (ICLR 2026), gated on Hugging Face. Access was requested and
approved by the user through HF's own UI (see reports/HANDOFF.md for the
full access-provisioning history, including a security note on a credentials
file that was explicitly NOT used). Requires `hf auth login` / HF_TOKEN set
in the actual shell environment that runs this code; do not hardcode or read
tokens from any file in this repo.

Smoke-tested: on the clean 3-object base scene, the concept prompt "colored
shape" at threshold=0.3 finds all 3 objects with high confidence (0.90-0.92).
On the decoy-insertion cases (2px/8px, high/low contrast), it finds the
decoy in 3 of 4 spot-checked conditions, missing only the hardest
(2px + low-contrast) -- a materially different, better-calibrated result
than Florence-2's 0/4 on the same spot checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MODEL_ID = "facebook/sam3"

_model = None
_processor = None


def load():
    global _model, _processor
    if _model is None:
        _model = Sam3Model.from_pretrained(MODEL_ID).to("cuda:0")
        _model.eval()
    if _processor is None:
        _processor = Sam3Processor.from_pretrained(MODEL_ID)
    return _model, _processor


@dataclass
class Detection:
    bboxes: list[list[float]]  # [x1, y1, x2, y2] pixel coords
    scores: list[float]


@torch.no_grad()
def detect(img: Image.Image, prompt: str = "colored shape", threshold: float = 0.3) -> Detection:
    model, processor = load()
    inputs = processor(images=img, text=prompt, return_tensors="pt").to(model.device)
    outputs = model(**inputs)
    results = processor.post_process_instance_segmentation(
        outputs, threshold=threshold, mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]
    bboxes = [b.tolist() for b in results["boxes"]]
    scores = [float(s.item()) for s in results["scores"]]
    return Detection(bboxes=bboxes, scores=scores)
