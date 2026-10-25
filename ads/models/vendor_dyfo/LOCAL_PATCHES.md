# vendor_dyfo (Apache-2.0)
- `LICENSE.txt` + `src/`: https://github.com/PKU-ICST-MIPL/DyFo_CVPR2025 commit debce29, `dyfo/src` copied VERBATIM (no edits). The MCTS class
  (src/policies/vstar/MCTS.py) is subclassed in ads/models/dyfo_runner.py, which replaces `generate` (vLLM server -> in-process HF Qwen2-VL-7B-Instruct,
  greedy), `get_expert_boxes` (FastAPI Lang-SAM server -> in-process LangSAM.predict, same thresholds 0.3/0.25) and `get_final_answer`
  (multiple-choice letter voting -> open-ended answer-string voting, same reward weighting and same all-zero fallback to the original image).
- `lang_sam_pkg/`: https://github.com/luca-medeiros/lang-segment-anything commit 918043e (Apache-2.0, LICENSE alongside), package `lang_sam`.
  Edit: `lang_sam/models/gdino.py` line 48: positional `box_threshold,` -> `threshold=box_threshold,` (the DyFo README's manual patch for transformers>=4.55; the
  README's other patch, batch `processor(images=..., text=...)`, is already present in this commit).
- Not used: the official vLLM server scripts, FastAPI expert server, POPE/V* data/eval scripts.
