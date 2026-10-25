"""V* / SEAL (Wu & Xie, CVPR 2024; github.com/penghao-wu/vstar, MIT) on a single PIL image.

End-to-end flow copied from the repo's app.py `inference()` (the repo's own single-image path):
 1. VQA LLM (craigwu/seal_vqa_7b) answers directly; if its output contains the "missing or unclear" message,
    the listed objects become search targets;
 2. VSM (craigwu/seal_vsm_7b) runs guided visual search (`visual_search`) per target;
 3. VQA LLM answers again with the located objects' crops + "Additional visual information to focus on" text.
Vendored (MIT, LICENSE included) in ads/models/vendor_vstar. Runs ONLY in .venv_vstar (Python 3.10,
torch 2.7.0+cu128, transformers 4.31.0): the repo's bundled LLaVA/VSM code targets that transformers version.
Local changes are listed in ads/models/vendor_vstar/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_vstar"
sys.path.insert(0, str(VEND))
sys.path.insert(0, str(VEND / "LLaVA"))

MISSING_MSG = "Sorry, I can not answer the question. Some visual information about the following objects is missing or unclear:"
FOCUS_MSG = "Additional visual information to focus on: "
_s = {}


def load():
    if _s:
        return _s
    import argparse
    from visual_search import parse_args, VSM
    from vstar_bench_eval import VQA_LLM
    a = argparse.Namespace(vqa_model_path="craigwu/seal_vqa_7b", vqa_model_base=None, conv_type="v1",
                           vsm_model_path="craigwu/seal_vsm_7b", minimum_size_scale=4.0, minimum_size=224)
    _s["args"] = a
    _s["vqa"] = VQA_LLM(a)
    vargs = parse_args([])
    vargs.version = a.vsm_model_path
    _s["vsm"] = VSM(vargs)
    return _s


@dataclass
class VStarAnswer:
    answer: str
    direct_answer: str
    missing_objects: list = field(default_factory=list)
    failed_objects: list = field(default_factory=list)
    found: list = field(default_factory=list)


@torch.no_grad()
def ask(pil_image: Image.Image, question: str, force_targets: list | None = None) -> VStarAnswer:
    from visual_search import visual_search
    from vstar_bench_eval import normalize_bbox, expand2square
    s = load(); vqa, vsm, a = s["vqa"], s["vsm"], s["args"]
    image = pil_image.convert("RGB")
    sq, _, _ = expand2square(image, tuple(int(x * 255) for x in vqa.image_processor.image_mean))
    prediction = vqa.free_form_inference(sq, question, max_new_tokens=512)
    missing = []
    if MISSING_MSG in prediction:
        m = prediction.split(MISSING_MSG)[-1]
        m = m[:-1] if m.endswith(".") else m
        missing = [x.strip() for x in m.split(",")]
    if force_targets:  # variant: skip the VQA model's own "what is missing" decision and search for given targets
        missing = list(force_targets)
    if not missing:
        return VStarAnswer(prediction, prediction)
    search_result, failed = [], []
    for name in missing:
        smallest = max(int(np.ceil(min(image.width, image.height) / a.minimum_size_scale)), a.minimum_size)
        final_step, _, ok, all_boxes = visual_search(vsm, image, name, confidence_low=0.3, target_bbox=None, smallest_size=smallest)
        if not ok:
            failed.append(name)
        if all_boxes is not None:
            for bb in all_boxes:
                bb[0] += final_step["bbox"][0]; bb[1] += final_step["bbox"][1]
                search_result.append({"bbox": bb.tolist(), "name": name})
        else:
            bb = final_step["detection_result"]
            bb[0] += final_step["bbox"][0]; bb[1] += final_step["bbox"][1]
            search_result.append({"bbox": bb.tolist(), "name": name})
    names = [r["name"] for r in search_result]
    bboxs = deepcopy([r["bbox"] for r in search_result])
    images_long = [False]
    objects_long = [True] * len(names) if len(names) <= 2 else [False] * len(names)
    crops = [vqa.get_object_crop(image, bb, patch_scale=1.2) for bb in bboxs]
    object_crops = torch.stack(crops, 0) if crops else None
    sq, left, top = expand2square(image, tuple(int(x * 255) for x in vqa.image_processor.image_mean))
    bl = []
    for bb in bboxs:
        bb[0] += left; bb[1] += top; bl.append(bb)
    bl = [normalize_bbox(bb, sq.width, sq.height) for bb in bl]
    msg = FOCUS_MSG
    for i, (nm, bb) in enumerate(zip(names, bl)):
        msg += "{} <object> at location [{:.3f},{:.3f},{:.3f},{:.3f}]".format(nm, *bb)
        msg += "; " if i != len(bl) - 1 else "."
    if failed:
        if names:
            msg = msg[:-1] + "; "
        for i, fo in enumerate(failed):
            msg += "{} not existent in the image".format(names[-1] if names else fo)  # repo app.py reuses object_name here
            msg += "; " if i != len(failed) - 1 else "."
    resp = vqa.free_form_inference(sq, msg + "\n" + question, object_crops=object_crops, images_long=images_long,
                                   objects_long=objects_long, temperature=0.0, max_new_tokens=512)
    return VStarAnswer(resp, prediction, missing, failed, search_result)
