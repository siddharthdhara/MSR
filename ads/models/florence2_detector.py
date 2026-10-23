"""Real open-vocabulary detector baseline (HANDOFF.md step 3/F2: "a REAL
dedicated detector", distinct from the VLM-enumeration approximation in
scripts/enumerate_recompute_baseline.py).

microsoft/Florence-2-large-ft, MIT license, ungated. SAM3 (facebook/sam3) is
gated on HF; the user requested gated access and asked to wait for approval
before using it (see reports/HANDOFF.md) -- Florence-2 is used here as an
available, REAL (not VLM-approximated) detector in the meantime, not a
long-term substitute for the SAM3 comparison the registry specifies.

Uses the natively-integrated `transformers.Florence2ForConditionalGeneration`
(transformers 5.16.1 ships this built in; no trust_remote_code needed). The
original `microsoft/Florence-2-large` checkpoint's custom remote code has
multiple undocumented-fix-required incompatibilities with this transformers
version (see git history / session notes for the two patches attempted and
abandoned in favor of this natively-supported checkpoint,
`florence-community/Florence-2-large-ft`, which loads cleanly with no
patching and no MISSING-weights warnings).

Sanity-checked: on the clean (no-decoy) base scene, correctly detects 3/3
objects via `<CAPTION_TO_PHRASE_GROUNDING>` with a generic "colored shapes"
prompt.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

MODEL_ID = "florence-community/Florence-2-large-ft"

_model = None
_processor = None


def load():
    global _model, _processor
    if _model is None:
        _model = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float16).to("cuda:0")
        _model.eval()
    if _processor is None:
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
    return _model, _processor


@dataclass
class Detection:
    bboxes: list[list[float]]  # [x1, y1, x2, y2] in original image pixel coords
    labels: list[str]


@torch.no_grad()
def detect(img: Image.Image, prompt: str = "colored shapes", max_new_tokens: int = 1024) -> Detection:
    """Open-vocabulary grounding via <CAPTION_TO_PHRASE_GROUNDING> -- the task
    mode found (empirically, this session) to best enumerate multiple small
    distinct objects on this toy scene domain, vs <OD>/<DENSE_REGION_CAPTION>
    which tended to return only 1 region on these flat-color primitive scenes."""
    model, processor = load()
    task = "<CAPTION_TO_PHRASE_GROUNDING>"
    text_in = task + prompt
    inputs = processor(text=text_in, images=img, return_tensors="pt").to(model.device, torch.float16)
    gen_ids = model.generate(
        input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
        max_new_tokens=max_new_tokens, num_beams=3,
    )
    text = processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
    result = processor.post_process_generation(text, task=task, image_size=(img.width, img.height))
    parsed = result[task]
    return Detection(bboxes=parsed["bboxes"], labels=parsed["labels"])
