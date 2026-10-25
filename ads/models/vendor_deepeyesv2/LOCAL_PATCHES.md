# Vendored from Visual-Agent/DeepEyesV2 (Apache-2.0; LICENSE kept alongside)
Files copied UNMODIFIED:
- inference_demo.py  <- evaluation/inference_demo/inference_demo.py (SYSTEM_PROMPT, USER_PROMPT, RETURN_PROMPT, INITIALIZATION_CODE_TEMPLATE, extract_* helpers, fix_python_indentation, maybe_resize_image_v2)
- prompt.py          <- reinforcement_learning/verl/workers/agent/envs/deepeyesv2/prompt.py (RETURN_CODE_PROMPT / RETURN_SEARCH_PROMPT used by the RL rollout env)
No edits. The multi-turn loop, the local code sandbox and the search stub are re-implemented in ads/models/deepeyesv2_runner.py (see its docstring for deviations).
