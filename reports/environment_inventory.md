# Environment Inventory (P00)

Collected 2026-10-23.

## Hardware
- GPU: 1x NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB VRAM, 0 MiB used at start.
- Driver: 595.71.05, CUDA 13.2 (torch built for cu128).
- CPU: 8 cores.
- RAM: 62 GB total, ~56 GB available at start.
- Disk `/data`: 2.0 TB total, 178 GB free (91% used — **constrained**, large model downloads must be budgeted).
- SLURM: not present (no `sinfo`). Single-host only; experiments run as local jobs, not a cluster queue.

## Software
- OS: Linux 6.14.0-1017-aws.
- Python 3.12.3 (system); project venv at `.venv` (`--system-site-packages`, inherits system torch/transformers/numpy/pandas/scipy/pillow).
- torch 2.7.0+cu128, torchvision 0.22.0+cu128, transformers 5.16.1 (5.20.2 available on PyPI, not installed), pillow 12.3.0, numpy 2.5.2, pandas 3.0.5, scipy 1.18.1, pytest 9.1.1.
- Added in venv: hypothesis, pyyaml, ruff, mypy, uv (installed but not used to re-lock — `pip freeze` used instead, see `requirements.lock.txt`).
- `git`, `latex`, `pdflatex` present at `/usr/bin`.

## Internet / access
- Outbound HTTPS confirmed reachable (huggingface.co, arxiv.org return HTTP 200).
- HF Hub: unauthenticated requests only (no `HF_TOKEN` set) — works but rate-limited; fine for small processor-only downloads, would throttle large multi-model weight downloads.
- No existing cached VLM weights found under `~/.cache/huggingface/hub` (only unrelated medical-imaging datasets/models from other projects on this shared machine).

## Pre-existing state at session start
- `/data/sid/submission-2/ADS_VLM_Complete_Research_Pack.zip` — the task spec pack (CLAUDE.md, TASK_LIST.md, CLAUDE_EXECUTION_PROMPT.md, BASELINE_REGISTRY.csv, EXPERIMENT_MATRIX.csv). No prior repo, no prior results, no prior git history for this project.
- Shared machine (`/data` is world-writable at top level; `/data/sid` is this user's private dir) with unrelated sibling projects (`abnormality-detection`, `universal-ct`, `slicer_samples`, `rebuttal`, `submission`) — **not touched**.

## Session scope decision (recorded, see also reports/plan_of_record.md)
User explicitly chose, when asked, to run **the real pilot only**: genuine P00–P06 execution (environment, literature spot-check, tiny synthetic benchmark, real processor-level collision test, honest GO/REDESIGN/NO-GO), with P07–P14 (full 3-model-family sweeps, A01–A24 ablation matrix, full paper) marked NOT STARTED with reasons — not simulated or fabricated. This matches CLAUDE.md's own anti-hallucination rules given a single-session, single-GPU, no-background-job environment.
