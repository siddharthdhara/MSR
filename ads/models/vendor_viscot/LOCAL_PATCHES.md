# Local changes to vendored Visual CoT (deepcs233/Visual-CoT, Apache-2.0)
Source: github.com/deepcs233/Visual-CoT (shallow clone, 2026-10-25). Only the `llava/` package is vendored; `llava/eval/` and `llava/serve/` are dropped,
and two reference files from llava/eval are kept verbatim for comparison: REF_model_cot_det_loader.py, REF_model_cot_loader.py.

Edits:
1. `llava/model/__init__.py`: commented out `from .language_model.llava_llamantk import ...` (the unused NTK variant hard-imports `flash_attn`, which is not installable on sm_120).
2. `llava/train/` removed (training only; needs flash_attn/deepspeed).
No other source modified. The single-image pipeline lives in ads/models/viscot_runner.py (cropwithbbox copied verbatim from the repo's model_cot_loader.py).
Env: .venv_viscot (py3.10, torch 2.7.0+cu128, transformers 4.31.0, tokenizers 0.13.3, accelerate 0.21.0, numpy<2). The repo pins transformers==4.37.2, but that
version already registers a "llava" config type and the vendored `AutoConfig.register("llava", ...)` raises ValueError, so 4.31.0 (the original LLaVA-1.5 pin, as in .venv_vstar) is used.
Model-name note: the vendored builder requires "llava" in the model name, so load_pretrained_model(..., model_name="llava-VisCoT-7b-336") is passed explicitly.
3. `llava/model/builder.py`: `low_cpu_mem_usage=True` -> `False` in the LlavaLlamaForCausalLM.from_pretrained call (with True the nested CLIP vision tower stayed on the meta device under torch 2.7 / transformers 4.31: "Cannot copy out of meta tensor"). The runner passes device_map=None and calls model.to("cuda").
