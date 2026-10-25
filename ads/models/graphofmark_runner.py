"""Graph-of-Mark (Frisoni et al., AAAI 2026 / arXiv 2603.06663; github.com/disi-unibo-nlp/graph-of-marks, MIT) visual prompting on a single PIL image.
GoM is a SET-OF-MARK-style *input preprocessor*: detector (default YOLOv8x, thr 0.5) -> SAM-HQ vit_h masks -> Depth-Anything-V2 -> geometric
relations -> scene graph, rendered back onto the image (boxes/masks/ids/relation arrows). The VLM then answers on the marked image.
We run the library's own code (vendor_graphofmark/gom, unmodified except see LOCAL_PATCHES.md) with its default detector/segmenter/depth models and
the paper's VQA-recommended preset style="gom_text_labeled" (+ apply_question_filter=True as in the README VQA example), plus the SoM baseline preset
"som_text" from the same code. VQA backbone = the paper's LLaVA-1.5-7B (llava-hf/llava-1.5-7b-hf), greedy, prompts from scripts/run_vqa_inference.py
(SYSTEM_VISUAL + USER_VISUAL, image-only mode 'visual'). Matched control: the same prompt on the UNMARKED image (direct_answer).
If the detector finds nothing, GoM returns the unmodified image (official behaviour in GoM.process) -> the marker run equals the control.
"""
from __future__ import annotations
import sys, time
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent / "vendor_graphofmark"))
VLM_ID = "llava-hf/llava-1.5-7b-hf"
# verbatim from scripts/run_vqa_inference.py of the official repo
SYSTEM_VISUAL = ("You are a multimodal assistant with spatial reasoning capabilities. "
                 "Use the visual scene graph in the image to interpret spatial relations "
                 "and answer questions grounded in the visual layout.")
USER_VISUAL = "Answer the question based on the spatial configuration in the image.\nQuestion: {question}"
_state = {}

def load():
    if not _state:
        from gom import GoM
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        _state["proc"] = AutoProcessor.from_pretrained(VLM_ID)
        vlm = LlavaForConditionalGeneration.from_pretrained(VLM_ID, torch_dtype=torch.float16).eval()  # load on CPU first
        for _ in range(500):  # shared GPU: retry until memory is available
            try: vlm.to("cuda:0"); break
            except torch.cuda.OutOfMemoryError:
                vlm.to("cpu"); torch.cuda.empty_cache(); time.sleep(30)
        else: raise RuntimeError("could not obtain GPU memory for LLaVA")
        _state["vlm"] = vlm
        for _ in range(500):
            try: _state["gom"] = GoM(device="cuda", output_dir="/tmp/gom_out"); break
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); time.sleep(30)
    return _state

@torch.inference_mode()
def vqa(img: Image.Image, question: str, scene_graph_text: str | None = None, max_new_tokens: int = 32) -> str:
    s = _state; proc, vlm = s["proc"], s["vlm"]
    user = USER_VISUAL.format(question=question)
    if scene_graph_text is not None:  # 'visual_textual' mode of the official script
        user = ("Answer the question based on the spatial configuration in the image and the graph description.\n"
                f"Scene Graph (Textual):\n{scene_graph_text}\nQuestion: {question}")
    prompt = f"{SYSTEM_VISUAL}\nUSER: <image>\n{user} ASSISTANT:"
    inputs = proc(text=prompt, images=img.convert("RGB"), return_tensors="pt").to(vlm.device, torch.float16)
    out = vlm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

@dataclass
class GoMAnswer:
    direct_answer: str
    answers: dict = field(default_factory=dict)   # style -> answer (visual mode)
    answers_vt: dict = field(default_factory=dict)  # style -> answer with textual scene graph
    meta: dict = field(default_factory=dict)       # style -> {n_boxes, labels, boxes, n_relations, scene_graph_text, size}
    images: dict = field(default_factory=dict)     # style -> marked PIL image (not serialised)

def ask(img: Image.Image, question: str, styles=("gom_text_labeled", "som_text")) -> GoMAnswer:
    from gom import ProcessingConfig
    s = load(); g = s["gom"]; img = img.convert("RGB")
    res = GoMAnswer(direct_answer=vqa(img, question))
    for st in styles:
        r = g.process(img, config=ProcessingConfig(question=question, style=st, apply_question_filter=True), save=False)
        res.answers[st] = vqa(r["output_image"], question)
        res.answers_vt[st] = vqa(r["output_image"], question, scene_graph_text=r.get("scene_graph_text") or "")
        res.meta[st] = {"n_boxes": len(r["boxes"]), "labels": list(r["labels"]), "scores": [round(float(x), 3) for x in r["scores"]],
                        "boxes": [[round(float(v), 1) for v in b] for b in r["boxes"]], "n_relations": len(r["relationships"]),
                        "scene_graph_text": (r.get("scene_graph_text") or "")[:800], "marked_size": list(r["output_image"].size),
                        "output_equals_input": r["output_image"].size == img.size and not r["boxes"]}
        res.images[st] = r["output_image"]
    return res
