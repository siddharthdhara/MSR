"""Entropy-Gradient Grounding (Gropl et al., ECCV'26) on LLaVA-1.6-Mistral-7B, wrapping the official inference code
(vendored git-ignored in ads/models/vendor_egg/, no upstream license). Mirrors eval_model() for one image/question,
loading the model once. Run with .venv_egg (py3.10, torch 2.7+cu128, transformers 4.37.2). Defaults = official CLI defaults.
Returns both the EGG answer and the matched direct (no-refinement) answer from the same checkpoint."""
from __future__ import annotations
import sys, types, tempfile, os
from pathlib import Path
VENDOR = str(Path(__file__).resolve().parent / "vendor_egg")
sys.path.insert(0, VENDOR)
import torch
from PIL import Image
from llava.constants import IMAGE_TOKEN_INDEX
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import get_model_name_from_path
import inference_llava as I
from utils import get_embedding

MODEL = "liuhaotian/llava-v1.6-mistral-7b"
ARGS = types.SimpleNamespace(criterion="ent", to_run=2, do_multi=False, layer=-1, plot=False, iterations=1,
                             grad_type="entropy", token_number=1, load_data=False, is15=False, temperature=0.0,
                             top_p=None, num_beams=1)
_S = {}

def load():
    disable_torch_init()
    name = get_model_name_from_path(MODEL)
    tok, model, proc, _ = load_pretrained_model(MODEL, None, name, device="cuda", use_flash_attn=False)
    model.config.mm_patch_merge_type = "flat"; model.requires_grad_(False)
    _S.update(tok=tok, model=model, proc=proc, name=name)

def _gen(embeds, sizes):
    m, tok = _S["model"], _S["tok"]
    with torch.no_grad():
        out = m.generate(None, attention_mask=None, inputs_embeds=embeds, images=None, image_sizes=sizes, do_sample=False,
                         temperature=0.0, top_p=None, num_beams=1, max_new_tokens=100, output_hidden_states=True,
                         return_dict_in_generate=True, use_cache=True)
    return tok.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()

def ask(img: Image.Image, question: str):
    m = _S["model"]
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "i.png"); img.convert("RGB").save(p)
        ds = I.VQADataset([{"text": question, "image": p}], False, "", _S["tok"], _S["proc"], m.config, conv_mode="mistral_instruct")
        input_ids, image_tensor, sizes = ds[0]
        sizes = (sizes,)
        input_ids = input_ids.unsqueeze(0).to("cuda"); image_tensor = image_tensor.unsqueeze(0).to("cuda")
        begin = (input_ids.flatten() == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0].item()
        embeds, att, pos = get_embedding(m, input_ids, image_tensor, sizes)
        direct = _gen(embeds.clone(), sizes)
        start = [ds.__getitem__(0, return_img=True)]
        emb, boxes, _, _ = I.run_refinement_loop(ARGS, m, input_ids, image_tensor, sizes, ds, 0, begin, start, embeds.clone(), att, pos, 576, 0)
        ids2, it2, _ = ds.__getitem__(0)
        e2, _, _ = get_embedding(m, ids2.unsqueeze(0).cuda(), it2.unsqueeze(0).cuda(), sizes)
        b2 = (ids2.flatten() == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0].item()
        refined = emb[:, begin:begin + 576 * len(boxes), :]
        final = torch.cat([e2[:, :b2], refined, e2[:, b2 + 576:]], dim=1)
        egg = _gen(final, sizes)
        torch.cuda.empty_cache()
        return {"egg": egg, "direct": direct, "n_boxes": len(boxes), "boxes_sizes": [list(b.size) for b in boxes]}
