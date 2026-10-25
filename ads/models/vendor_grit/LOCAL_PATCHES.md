# Local changes to vendored GRIT (UCSB-AI/GRIT, MIT)
Source: github.com/UCSB-AI/GRIT (depth-1 clone, 2026-10-25; LICENSE copied as-is). The repo is a TRL/DeepSpeed training fork; we do NOT vendor it.
`grit_prompts.py` = verbatim prompt suffix and bbox regex from README "Inference" snippet, and MIN/MAX_PIXELS from gradio_qwen.py (no edits).
Inference is re-implemented in ads/models/grit_runner.py following the README snippet (sdpa instead of flash-attn; explicit use_cache=True, see runner docstring).
