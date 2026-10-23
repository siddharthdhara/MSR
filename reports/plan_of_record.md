# Plan of Record (P00)

## Scope for this session
Per explicit user decision (asked via clarifying question, 2026-10-23): execute a **real pilot only** —
genuine P00–P06 work with actual evidence, not a full P00–P14 CVPR submission. This is a deliberate,
user-approved scope reduction, not a silent one (CLAUDE.md sec.1/10 requires flagging scope changes).

Rationale: the full CLAUDE_EXECUTION_PROMPT/TASK_LIST spec (3 open VLM families, >=2000 synthetic
originals, full A01-A24 ablation matrix, published-baseline reproduction for ~15 methods, theory proofs,
compiled CVPR-template paper) requires sustained multi-day/multi-GPU-week work. This session has one
GPU, one sitting, and no mechanism for the user to check on true background jobs after the session ends.
Representing that scope as "done" would violate CLAUDE.md sec.3 (no fabricated results/completion claims).

## What this session actually delivers (evidence-backed)
- P00: repo scaffold, pinned venv (`requirements.lock.txt`), git history, directory structure per
  TASK_LIST.md sec.12.
- P01 (partial): spot-verified 6 of the ~25 seed literature entries via live fetch (not from model
  memory) — see `literature/registry.csv`. All 6 checked entries are real (title/authors/venue match).
  This is evidence the seed list is *not* fabricated, but is far short of full-text reads of all ~25
  papers + citation-chain search required for a real novelty claim (TASK_LIST sec.2 "blocking for
  claiming novelty"). **Full literature audit is NOT STARTED.**
- P02 (partial): minimal scene/object/edit-op schema in `ads/scene_graph/generator.py`, additive-only
  insertion, with 5 passing pytest unit tests (`tests/unit/test_scene_graph.py`) covering pixel
  preservation outside edit region and content-hash sensitivity. This is a toy stand-in for the full
  CLEVR-Ref+-based generator + executable query DSL + truth tables (NOT STARTED: relational/negation/
  counting queries, four-transition labeling, property-based tests beyond the 5 written).
- P03: real processor capture for **one** model (Qwen/Qwen2.5-VL-3B-Instruct), at the T_pre/T_tokens
  stage only (`pixel_values`, `image_grid_thw`). T_vision/T_projector (requires full model weights +
  forward pass) **NOT STARTED**.
- P04 (minimal): 6-pair synthetic set at default resolution + 8-pair set at forced minimum resolution;
  far below the >=300-500-pair pilot target in TASK_LIST sec.3.3. No human/QC audit (0 of the >=200-pair
  manual QA target).
- P05/F1: genuine exact-collision search executed (not simulated) — see Results below and `reports/go_no_go.md`.
- P06/F2: **NOT STARTED.** No baseline (V*, ZoomEye, SAM3, tiling, etc.) was actually run this session —
  zero GPU-hours spent on model inference beyond the image *processor* (no LLM/vision-tower forward pass).

## Explicitly NOT STARTED (reasons, not fabricated)
- P07 theory proofs/counterexamples beyond informal notes: NOT STARTED — contingent on a GO decision,
  and this pilot's finding is closer to REDESIGN/NO-GO for the *exact*-collision framing (see go_no_go.md).
- P08-P14 (attack expansion, full baseline suite, hyperparameter sweeps, sealed test, A01-A24 ablations,
  manuscript, artifact packaging): NOT STARTED. Reason: out of session scope by explicit user choice;
  each requires real GPU inference runs, real baseline repos cloned/run, and multi-day wall clock.
- BASELINE_REGISTRY.csv / experiments/experiment_matrix.csv: copied into the repo but left with their
  original NOT_STARTED status — no row was marked complete/run without an actual run ID, per CLAUDE.md
  sec.3 "every LaTeX table cell must have a provenance lookup" (no table exists yet because no baseline ran).

## Next executable command (if continuing)
See `reports/HANDOFF.md`.
