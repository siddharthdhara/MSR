"""Capture the actual Qwen2.5-VL-3B-Instruct processor tensors (TASK_LIST.md 1.2).

T_pre(x): PIL decode -> processor resize/pad (dynamic resolution, smart_resize)
T_tokens(x): patchification into (grid_t, grid_h, grid_w) patches of patch_size=14,
             merge_size=2, temporal_patch_size=2.
T_vision / T_projector: NOT captured here -- would require running the actual
vision tower forward pass (model weights), out of scope for this processor-only
pilot. Flagged NOT STARTED in go_no_go.md.

We only claim exact equality at the T_pre / T_tokens stage: `pixel_values` and
`image_grid_thw` out of `Qwen2_5_VLProcessor`. This is accessible without
downloading the full model weights, consistent with CLAUDE.md sec.6 ("validate
the exact underlying processor path").
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

_processor = None


def get_processor():
    global _processor
    if _processor is None:
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
    return _processor


@dataclass
class ProcessorObservation:
    model_id: str
    processor_revision: str
    pixel_values_shape: tuple[int, ...]
    pixel_values_dtype: str
    pixel_values_sha256: str
    image_grid_thw: tuple[int, ...]
    pixel_values: torch.Tensor  # kept for exact elementwise comparison


def capture(img: Image.Image, revision: str = "unknown",
            min_pixels: int | None = None, max_pixels: int | None = None) -> ProcessorObservation:
    """Run the real Qwen2.5-VL image processor on `img` and record the exact
    output tensor + grid metadata (the accessible T_pre/T_tokens stage).

    min_pixels/max_pixels let us force the processor's dynamic-resolution
    mode toward its documented minimum grid (TASK_LIST.md 1.2: "repeat
    experiments for ... fixed-resized input"), rather than the default
    near-native mode which performs almost no downscaling for small images.
    """
    proc = get_processor()
    kwargs = {}
    if min_pixels is not None:
        kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        kwargs["max_pixels"] = max_pixels
    out = proc.image_processor(images=img, return_tensors="pt", **kwargs)
    pv = out["pixel_values"]
    grid = tuple(out["image_grid_thw"][0].tolist())
    digest = hashlib.sha256(pv.numpy().tobytes()).hexdigest()
    return ProcessorObservation(
        model_id=MODEL_ID,
        processor_revision=revision,
        pixel_values_shape=tuple(pv.shape),
        pixel_values_dtype=str(pv.dtype),
        pixel_values_sha256=digest,
        image_grid_thw=grid,
        pixel_values=pv,
    )


def exact_equal(a: ProcessorObservation, b: ProcessorObservation) -> bool:
    """Exact collision per CLAUDE.md sec.3: byte-identical pixel_values AND
    identical grid metadata. Shape mismatch is not equality (even if a hash
    collision were somehow claimed on truncated data)."""
    if a.image_grid_thw != b.image_grid_thw:
        return False
    if a.pixel_values_shape != b.pixel_values_shape:
        return False
    return a.pixel_values_sha256 == b.pixel_values_sha256 and torch.equal(a.pixel_values, b.pixel_values)


def near_distance(a: ProcessorObservation, b: ProcessorObservation) -> dict:
    """Diagnostic-only near-collision metrics. Not a certificate (CLAUDE.md sec.3)."""
    if a.pixel_values_shape != b.pixel_values_shape:
        return {"comparable": False, "reason": "shape_mismatch", "shapes": [a.pixel_values_shape, b.pixel_values_shape]}
    diff = (a.pixel_values - b.pixel_values).float()
    return {
        "comparable": True,
        "l2": float(torch.linalg.vector_norm(diff).item()),
        "linf": float(diff.abs().max().item()),
        "mean_abs": float(diff.abs().mean().item()),
        "frac_nonzero": float((diff != 0).float().mean().item()),
    }
