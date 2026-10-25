"""Visual Funnel (Jung et al., CVPR 2026 Findings; github.com/wo0jun/Visual-Funnel, no declared license -> vendored copy git-ignored).
Training-free: contextual attention map from a localization prompt (layer 22, last token) -> attention entropy -> portfolio
[original, focal, alpha1, alpha2] crops -> answer with all four images. Per-image wrapper around the repo's own functions
(run.run_visual_funnel takes a file path; this takes a PIL image; body otherwise identical). Backbone: Qwen2.5-VL-3B-Instruct (same as our
3B direct baseline; the repo's info.py default is a different size). Max visual tokens 256 (repo: max_pixels=256*28*28).
Run in .venv_as (transformers 4.57.1). attn_implementation="eager" is required because attention maps are read from output_attentions.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch
from PIL import Image
VEND = Path(__file__).resolve().parent / "vendor_visual_funnel"
sys.path.insert(0, str(VEND))
from visual_funnel_attention import encode_image_base64, extract_contextual_attention, prepare_qwen2_5_input
from visual_funnel_utils import build_visual_funnel_portfolio, visual_funnel_images

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
INPUT_SIZE = 224
_s = {}

def load():
    if not _s:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        mp = 256 * 28 * 28
        m = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                               attn_implementation="eager").to("cuda").eval()
        p = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=mp); p.image_processor.size["longest_edge"] = mp
        _s.update(model=m, proc=p)
    return _s

def _answer(images, question, model, proc):
    prompt = f"{question} Answer the question using a single word or phrase."
    content = [{"type": "image", "image": f"data:image;base64,{encode_image_base64(i)}"} for i in images] + [{"type": "text", "text": prompt}]
    inputs = prepare_qwen2_5_input([{"role": "user", "content": content}], proc).to(model.device, torch.bfloat16)
    out = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    txt = proc.batch_decode([o[len(i):] for i, o in zip(inputs.input_ids, out)], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return txt.strip()

@torch.no_grad()
def ask(img: Image.Image, question: str):
    s = load(); model, proc = s["model"], s["proc"]
    img = img.convert("RGB")
    original = _answer([img], question, model, proc)
    att = extract_contextual_attention("qwen2_5", img, question, model, proc)
    port = build_visual_funnel_portfolio(att, img.size, INPUT_SIZE, base_scale=1.0, alpha1_base=1.2, alpha1_entropy=0.6, alpha2_base=1.6, alpha2_entropy=1.2)
    images, views = visual_funnel_images(img, port["bboxes"], "original,focal,alpha1,alpha2")
    vf = _answer(images, question, model, proc)
    return {"original_answer": original, "visual_funnel_answer": vf, "focal_bbox": [float(x) for x in port["bboxes"]["focal"]]}
