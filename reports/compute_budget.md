# Compute Budget (P00)

## Consumed this session (actual, measured)
- GPU-seconds for model inference: **0**. Only the HF `AutoProcessor`/`Qwen2VLImageProcessor` ran
  (CPU-side image preprocessing: PIL render + tensor normalization/patchify). No vision-tower or LLM
  forward pass was executed — the processor download pulled only the small preprocessor config JSON and
  tokenizer files, not the ~6GB model weights.
- Wall clock: pilot scripts (`scripts/find_collisions.py` + inline forced-min-res variant) ran in
  under 5 seconds total CPU time, confirmed via script output timestamps.
- Disk: processor/tokenizer cache for Qwen2.5-VL-3B-Instruct added to `~/.cache/huggingface/hub`
  (small, config/tokenizer files only — did not check exact bytes but it is not the multi-GB weight
  shard download).
- Network: ~10 WebFetch calls (literature verification) + 1 HF Hub processor pull.

## Remaining budget available (not yet spent)
- GPU: 1x RTX PRO 6000, 97.9 GB VRAM, fully idle — sufficient for one 7-8B VLM at a time in bf16/fp16
  (~16 GB) with room for a second concurrently, or batched inference.
- Disk: 178 GB free on `/data` — enough for 2-3 VLM weight sets (7-8B bf16 ~15GB each) plus small
  datasets, but NOT enough headroom to cache many published baselines' full repos/checkpoints/eval
  data simultaneously (TASK_LIST sec.6.2 lists ~8 published methods). Disk budget must be tracked
  explicitly in any future session (91% already used by pre-existing unrelated projects on this shared
  machine) before downloading additional checkpoints.
- No SLURM/cluster — all future GPU work is single-host, single-GPU, serial queueing.

## Estimate for full TASK_LIST scope (not committed, for planning only)
Order-of-magnitude, not a quote: full literature audit (~25 papers, full-text) is researcher-days of
reading even if tooled; 3-model-family x multi-baseline x >=2000-example matched-budget evaluation with
real inference is plausibly 50-200+ GPU-hours depending on attack-search iteration counts; full A01-A24
ablation matrix at 3 seeds each multiplies this further. This confirms the P00 decision to scope this
session to the pilot only.
