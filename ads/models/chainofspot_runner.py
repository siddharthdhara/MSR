"""Chain-of-Spot (Liu, Dong, Rao, Zhou, Lu; arXiv 2403.12966; github.com/dongyh20/Chain-of-Spot, Apache-2.0) on one PIL image.

Re-implements, for a single image, the repo's official CoS inference loop llava/eval/model_vqa_loader_CoS.py (kept verbatim for
reference as vendor_chainofspot/REF_model_vqa_loader_CoS.py), checkpoint Zuyan/llava-CoS-13B (LLaVA-1.5-13B fine-tuned for CoS):
 stage 1: '<image>\\nTo answer the question: "<q>", what is the region of interest in the image?' (conv vicuna_v1, greedy,
          max_new_tokens=128) -> "[x0, y0, x1, y1]" fractions of the square-padded image;
 stage 2: crop = expand2square(image).crop(fractions * size) (on parse failure the repo keeps the un-cropped image and prints
          'Error in cropping the image'; we do the same and flag roi_parse_ok=False); conversation [user: stage-1 prompt,
          assistant: stage-1 output, user: 'The region of interest in the image is <image>\\n. Answer the question: "<q>"'],
          images concatenated along dim 1 as the repo does (model.forward chunks them into image / image_crop).
Direct (no-ROI) control = same checkpoint, plain '<image>\\n<q>' with the original image only.
Vendored (Apache-2.0, LICENSE kept) in ads/models/vendor_chainofspot. Run ONLY in .venv_chainofspot (py3.10, torch 2.7.0+cu128,
transformers 4.31.0 as pinned by the repo). fp16 (repo default). See vendor_chainofspot/LOCAL_PATCHES.md.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_chainofspot"
sys.path.insert(0, str(VEND))

MODEL_ID = "Zuyan/llava-CoS-13B"
CONV_MODE = "vicuna_v1"
_s = {}


def load():
    if _s:
        return _s
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    disable_torch_init()
    tok, model, proc, _ = load_pretrained_model(MODEL_ID, None, "llava-CoS-13B", device_map=None)
    model.to("cuda").eval()
    _s.update(tok=tok, model=model, proc=proc)
    return _s


@dataclass
class CoSAnswer:
    answer: str
    direct_answer: str
    roi_text: str
    roi_parse_ok: bool = True
    crop_box: list = field(default_factory=list)


@torch.inference_mode()
def _gen(s, msgs, image_tensor):
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token
    tok, model = s["tok"], s["model"]
    conv = conv_templates[CONV_MODE].copy()
    for role, m in msgs:
        conv.append_message(conv.roles[role], m)
    conv.append_message(conv.roles[1], None)
    ids = tokenizer_image_token(conv.get_prompt(), tok, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to("cuda")
    out = model.generate(ids, images=image_tensor, do_sample=False, temperature=0.0, top_p=None, num_beams=1, max_new_tokens=128, use_cache=True)
    text = tok.batch_decode(out[:, ids.shape[1]:], skip_special_tokens=True)[0].strip()
    if text.endswith(conv.sep2): text = text[:-len(conv.sep2)]
    return text.strip()


def ask(pil_image: Image.Image, question: str) -> CoSAnswer:
    from llava.mm_utils import process_images, expand2square
    s = load(); proc, model = s["proc"], s["model"]
    image = pil_image.convert("RGB"); q = question.strip()
    t0 = process_images([image], proc, model.config).to(dtype=torch.float16, device="cuda")  # (1,3,H,W)
    direct = _gen(s, [(0, "<image>\n" + q)], t0)
    qs1 = '<image>\nTo answer the question: "' + q + '", what is the region of interest in the image?'
    roi = _gen(s, [(0, qs1)], t0)
    crop_img, ok, box = image, True, []
    try:
        nums = roi[1:-1].split(", ")
        sq = expand2square(image, tuple(int(x * 255) for x in proc.image_mean))
        x, y = sq.size
        box = [x * float(nums[0]), y * float(nums[1]), x * float(nums[2]), y * float(nums[3])]
        crop_img = sq.crop(tuple(box))
    except Exception:
        ok, crop_img, box = False, image, []  # repo behaviour: 'Error in cropping the image', keeps the full image
    t_crop = process_images([crop_img], proc, model.config)[0].to(dtype=torch.float16, device="cuda")
    t_both = torch.cat((t0, t_crop.unsqueeze(0)), dim=1)
    qs2 = f'The region of interest in the image is <image>\n. Answer the question: "{q}"'
    ans = _gen(s, [(0, qs1), (1, roi), (0, qs2)], t_both)
    return CoSAnswer(ans, direct, roi, ok, [float(v) for v in box])
