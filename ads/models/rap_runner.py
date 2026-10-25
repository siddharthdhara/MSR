"""RAP, Retrieval-Augmented Perception (Wang et al., ICML 2025 Oral; github.com/DreamMr/RAP; arXiv 2503.01222) on one PIL image.
Upstream has NO LICENSE file, so ads/models/vendor_rap/ and .venv_rap/ are git-ignored (not redistributable).

Uses the repo's own LLaVA-1.5 path (rap/vlm/llava/llava.py::LLaVA, BaseModel.rag() = VisRAG-Ret patch retrieval + the
retrieval/answer-confidence tree search, then generate_inner on the retrieved patch mosaic). The repo's `play.py` demo (the
single-image script) only wires LLaVA-OneVision-0.5B; the LLaVA-1.5 path is driven the same way, with the settings of the repo's
scripts/run_llava1d5_7b_rap.sh: model liuhaotian/llava-v1.5-7b, retriever openbmb/VisRAG-Ret, max_step=80, bias_value=0.2, and the
code's default rag_image_size=224 for images <=5096 px. Qwen3-VL / OneVision paths were not used.
direct_answer = same LLaVA-1.5-7B, same generation settings, no RAP (generate(..., no_rag=True)).
Run ONLY in .venv_rap (py3.10, torch 2.8.0+cu128, transformers 4.46.3, LLaVA-NeXT `llava` pinned at bce12e4).
Statistics (kept patches, #confidence evaluations) are read by wrapping BaseModel.map2image/_answer_confidence; no logic changed.
"""
from __future__ import annotations
import os, sys, tempfile, contextlib, io
from dataclasses import dataclass, field
from pathlib import Path
import torch
from PIL import Image

VEND = Path(__file__).resolve().parent / "vendor_rap"
sys.path.insert(0, str(VEND))
MODEL_PATH = "liuhaotian/llava-v1.5-7b"
RAG_PATH = "openbmb/VisRAG-Ret"
MAX_STEP = 80
_s = {}


def load():
    if _s:
        return _s
    import functools
    import llava.model.builder as B
    # deviation: NeXT's load_pretrained_model defaults to attn_implementation="flash_attention_2" (flash-attn is not installable on sm_120); use sdpa
    if not getattr(B.load_pretrained_model, "_sdpa", False):
        _f = functools.partial(B.load_pretrained_model, attn_implementation="sdpa"); _f._sdpa = True
        B.load_pretrained_model = _f
    from rap.vlm.llava.llava import LLaVA
    try:
        m = LLaVA(model_path=MODEL_PATH, max_step=MAX_STEP, bias_value=0.2, rag_model_path=RAG_PATH)
    except SystemExit:  # repo calls exit(-1) when load_pretrained_model fails (here: shared-GPU OOM / see log); surface as retryable
        raise RuntimeError("out of memory (LLaVA init called exit(-1); see log)")
    if m.rag_model is None:  # repo swallows load errors (warning only); the observed cause is a CUDA OOM on the shared GPU -> let the caller retry
        import gc; del m; gc.collect(); torch.cuda.empty_cache()
        raise RuntimeError("out of memory (VisRAG-Ret failed to load; repo swallowed the error, see log)")
    _s["m"] = m
    return _s


@dataclass
class RAPAnswer:
    answer: str
    direct_answer: str
    rag_image_size: int = 224
    n_patches_total: int = 0
    n_patches_kept: int = 0
    kept_patch_ids: list = field(default_factory=list)
    steps: int = 0
    answer_score: float | None = None


def _gen(m, img, q, no_rag):
    msg = [dict(type="image", value=img), dict(type="text", value=q)]
    with contextlib.redirect_stdout(io.StringIO()):  # generate_inner print()s the prompt
        return m.generate(msg, no_rag=no_rag)


def ask(pil_image: Image.Image, question: str) -> RAPAnswer:
    m = load()["m"]; image = pil_image.convert("RGB"); q = question.strip()
    direct = _gen(m, image, q, True)
    calls = {"mats": [], "n_conf": 0}
    o_map, o_conf = m.map2image, m._answer_confidence
    def map2image(image_matrix, image_patch_list, chunk_size):
        calls["mats"].append(image_matrix.clone()); return o_map(image_matrix, image_patch_list, chunk_size)
    def conf(*a, **k):
        calls["n_conf"] += 1; return o_conf(*a, **k)
    m.map2image, m._answer_confidence = map2image, conf
    try:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "scene.png"); image.save(p)
            msg = [dict(type="image", value=p), dict(type="text", value=q)]
            with contextlib.redirect_stdout(io.StringIO()):
                ans = m.generate(msg, no_rag=False)
    finally:
        m.map2image, m._answer_confidence = o_map, o_conf
    final = calls["mats"][-1]  # rag() ends with map2image(optimal image matrix)
    ids = sorted(int(v) for v in final.flatten().tolist() if v > 0)
    w, h = image.size; cs = 224
    total = (-(-w // cs)) * (-(-h // cs))
    return RAPAnswer(ans, direct, cs, total, len(ids), ids, calls["n_conf"])
