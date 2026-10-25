# Local changes to vendored Pixel Reasoner (TIGER-AI-Lab/Pixel-Reasoner, MIT)
Source: github.com/TIGER-AI-Lab/Pixel-Reasoner (depth-1 clone, 2026-10-25). Only LICENSE is copied as-is. The official eval pipeline is a vLLM+ray
training/eval stack (curiosity_driven_rl/); we do NOT vendor it. `pr_tools.py` contains verbatim excerpts from
`curiosity_driven_rl/openrlhf/trainer/ppo_utils/experience_maker.py` (CropImageNormalized, SelectFrames, parse_last_tool, resize_cropped, tool_start/tool_end)
and the `vcot` / `notool` guideline strings from `openrlhf/datasets/prompts_dataset.py`.
Edits to the excerpts: (1) `to_rgb` made a module-level function (unchanged body); (2) `crop_image_normalized` wrapper added that calls
`CropImageNormalized().call` (the official code passes `self.operations[name].call`); (3) `resize_cropped` takes explicit min/max pixels
(official reads DEFAULT_* from env when None) and the debug print was removed; (4) the unused `ZoomIn` tool and `execute_tool` video branches were dropped.
The loop is re-implemented in ads/models/pixelreasoner_runner.py (HF generate instead of vLLM). Needs qwen-agent (+soundfile, python-dateutil) in .venv_pixelreasoner.
Note: HF model card lists apache-2.0 for the weights; the GitHub repo is MIT.
