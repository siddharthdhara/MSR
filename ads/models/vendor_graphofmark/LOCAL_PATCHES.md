# Vendored from disi-unibo-nlp/graph-of-marks (MIT; LICENSE kept alongside), directory src/gom -> gom/
No edits to any vendored file. Installed deps in .venv_graphofmark (py3.12, torch 2.7.1+cu128, transformers 4.57.1) via `pip install graph-of-marks_src[all]` then the pip copy of graph-of-mark was uninstalled so the vendored copy is imported (sys.path in ads/models/graphofmark_runner.py).
Default models are downloaded at first use: YOLOv8x (ultralytics, AGPL-3.0 package/weights, not vendored), SAM-HQ vit_h (HF lkeab/hq-sam), Depth-Anything-V2 vitl, CLIP.
The VQA prompts (SYSTEM_VISUAL/USER_VISUAL...) in the runner are copied verbatim from scripts/run_vqa_inference.py (that script uses vLLM, which we do not use; HF generate instead).
