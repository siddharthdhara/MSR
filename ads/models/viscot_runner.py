"""Visual CoT / VisCoT (Shao et al., NeurIPS 2024; github.com/deepcs233/Visual-CoT, Apache-2.0) on a single PIL image.

Re-implements, for one image, the official two-turn pipeline of scripts/v1_5/eval/cot_benchmark.sh:
 stage 1 (llava/eval/model_cot_det_loader.py): prompt "<question>. Please provide the bounding box coordinate of the region that
   can help you answer the question better." (conv vicuna_v1, greedy, max_new_tokens=128) -> "[x0, y0, x1, y1]" normalised
   to the square-padded image;
 stage 2 (llava/eval/model_cot_loader.py --with-cot): conversation [user: <image>+question, assistant: bbox, user: "<image>\n
   Please answer the question based on the original image and local detail image."+question], images = [original, crop]
   where the crop is cropwithbbox() (square crop around the box, side >= 112 px of the padded-square frame).
Direct (no-zoom) control = the same checkpoint's official non-CoT path (with_cot=False): plain question, single image.
Vendored (Apache-2.0, LICENSE kept) in ads/models/vendor_viscot. Run ONLY in .venv_viscot (py3.10, torch 2.7.0+cu128,
transformers 4.37.2, the version pinned by the repo). See vendor_viscot/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_viscot"
sys.path.insert(0, str(VEND))

MODEL_ID = "deepcs233/VisCoT-7b-336"
CONV_MODE = "vicuna_v1"
DET_SUFFIX = ". Please provide the bounding box coordinate of the region that can help you answer the question better."
ANS_SUFFIX = "\nPlease answer the question based on the original image and local detail image."
_s = {}


def load():
    if _s:
        return _s
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    disable_torch_init()
    # official builder only accepts model names containing "llava"; the official dir name "VisCoT-7b-336" does not, so name it explicitly
    tok, model, proc, _ = load_pretrained_model(MODEL_ID, None, "llava-VisCoT-7b-336", device_map=None)
    model.to("cuda").eval()
    _s.update(tok=tok, model=model, proc=proc)
    return _s


def cropwithbbox(pil_img, sub_image_info):  # verbatim from llava/eval/model_cot_loader.py
    width, height = pil_img.size
    x_min, y_min, x_max, y_max = sub_image_info
    if sum([x_min, y_min, x_max, y_max]) < 5:
        x_min = x_min * max(width, height); y_min = y_min * max(width, height)
        x_max = x_max * max(width, height); y_max = y_max * max(width, height)
    if width > height:
        overlay = (width - height) // 2
        y_min = max(0, y_min - overlay); y_max = max(0, y_max - overlay)
    else:
        overlay = (height - width) // 2
        x_min = max(0, x_min - overlay); x_max = max(0, x_max - overlay)
    center_point = [(x_min + x_max) // 2, (y_min + y_max) // 2]
    half_sizes = [(x_max - x_min) // 2, (y_max - y_min) // 2]
    cropped_half_size = max(max(half_sizes), 112)
    upper_left_point = [center_point[0] - cropped_half_size, center_point[1] - cropped_half_size]
    if upper_left_point[0] < 0: center_point[0] += (-upper_left_point[0])
    if upper_left_point[1] < 0: center_point[1] += (-upper_left_point[1])
    lower_right_point = [center_point[0] + cropped_half_size, center_point[1] + cropped_half_size]
    if lower_right_point[0] > width: center_point[0] -= (lower_right_point[0] - width)
    if lower_right_point[1] > height: center_point[1] -= (lower_right_point[1] - height)
    region = [max(0, center_point[0] - cropped_half_size), max(0, center_point[1] - cropped_half_size),
              min(width, center_point[0] + cropped_half_size), min(height, center_point[1] + cropped_half_size)]
    return pil_img.crop(region), region


@dataclass
class VisCoTAnswer:
    answer: str
    direct_answer: str
    bbox_text: str
    bbox: list = field(default_factory=list)
    bbox_parse_ok: bool = True
    crop_region: list = field(default_factory=list)


@torch.inference_mode()
def _gen(s, conv_msgs, images):
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.mm_utils import tokenizer_image_token, process_images
    tok, model, proc = s["tok"], s["model"], s["proc"]
    conv = conv_templates[CONV_MODE].copy()
    for role, msg in conv_msgs:
        conv.append_message(conv.roles[role], msg)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    ids = tokenizer_image_token(prompt, tok, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to("cuda")
    t = process_images(images, proc, model.config).to(dtype=torch.bfloat16, device="cuda")
    out = model.generate(ids, images=t, do_sample=False, temperature=0.0, top_p=None, num_beams=1, max_new_tokens=128, use_cache=True)
    text = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)[0].strip()
    stop = conv.sep2
    if text.endswith(stop): text = text[:-len(stop)]
    return text.strip()


def ask(pil_image: Image.Image, question: str) -> VisCoTAnswer:
    s = load(); image = pil_image.convert("RGB")
    q = question.strip()
    # direct control: official non-CoT path, plain question + single image
    direct = _gen(s, [(0, "<image>\n" + q)], [image])
    # stage 1: bbox prediction
    bbox_text = _gen(s, [(0, "<image>\n" + q.lower() + DET_SUFFIX)], [image])
    ok = True
    try:
        coords = [float(x) for x in bbox_text.replace(" .", "").replace("[", "").replace("]", "").split(", ")]
        assert len(coords) == 4
    except Exception:
        coords, ok = [0.0, 0.0, 1.0, 1.0], False  # official fallback
    crop, region = cropwithbbox(image, coords)
    # stage 2: answer from [original, crop]
    msgs = [(0, "<image>\n" + q), (1, bbox_text), (0, "<image>" + ANS_SUFFIX + q)]
    ans = _gen(s, msgs, [image, crop])
    return VisCoTAnswer(ans, direct, bbox_text, coords, ok, [float(v) for v in region])
