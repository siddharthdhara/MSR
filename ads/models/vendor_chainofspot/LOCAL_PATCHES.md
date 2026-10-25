# Local changes to vendored Chain-of-Spot (dongyh20/Chain-of-Spot, Apache-2.0)
Source: github.com/dongyh20/Chain-of-Spot (shallow clone, 2026-10-25). Only the `llava/` package is vendored; `llava/eval/`, `llava/serve/` dropped;
`llava/eval/model_vqa_loader_CoS.py` kept verbatim as REF_model_vqa_loader_CoS.py.
Edits: `llava/train/` removed (training only). No source file modified. Single-image pipeline: ads/models/chainofspot_runner.py.
Env: .venv_chainofspot (py3.10, torch 2.7.0+cu128, transformers 4.31.0, tokenizers 0.13.3, accelerate 0.21.0, numpy<2).
3. `llava/model/builder.py` line 103: `low_cpu_mem_usage=True` -> `False` (nested CLIP tower stayed on meta under torch 2.7); runner passes device_map=None and calls model.to("cuda"). Same as vendor_viscot patch 3.
