# Mini-o3 vendored source (Apache-2.0; LICENSE + Notice.txt kept alongside)
Upstream: https://github.com/Mini-o3/Mini-o3 @ 2c5a0dedb5279eff2c0e6049aac05de97bf7a2b3 (fetched 2026-10-25)

Files and provenance (no edits to code bodies):
- `constants.py`  = verl/trainer/constants.py (system prompt `tool_crop`, multi-turn observation prompt, error prompt), verbatim.
- `function_tools.py` = verl/workers/rollout/vllm_rollout/function_tools.py (`crop_image`, `prepare_grounding_inputs_multi_turn`), verbatim.
- `process_image.py` = only the `process_image` function from verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py, plus a 3-line module docstring/typing import header added by us.

The official inference path is the verl multi-turn vLLM rollout (verl/workers/rollout/vllm_rollout/vllm_async_engine.py, `_async_rollout_a_request`),
which needs Ray/FSDP/vLLM. It is re-implemented with plain transformers generation in ads/models/minio3_runner.py (see that docstring for deviations).
