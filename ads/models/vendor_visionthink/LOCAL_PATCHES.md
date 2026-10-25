# Local changes to vendored VisionThink (dvlab-research/VisionThink, Apache-2.0)
Source: github.com/dvlab-research/VisionThink (depth-1 clone, 2026-10-25; LICENSE and Notice.txt copied as-is). The repo is a verl fork (training) plus
scripts/vllm_tool.py (lmms-eval + vLLM wrapper for evaluation); we do NOT vendor the verl tree.
`vt_prompts.py` = verbatim copies of TOOL_CALL_SYSTEM_PROMPT, TOOL_CALL_MULTI_TRUN_PROMPT, ERROR_INFO_MULTI_TURN_PROMPT and the `tool_call` prompt_template
string from scripts/vllm_tool.py (only change: they are collected into a standalone module; no text edits).
The single-sample eval loop (downsample 2x -> generate -> resize_image tool returns the original -> second round) is re-implemented in
ads/models/visionthink_runner.py with HF generate instead of vLLM.
