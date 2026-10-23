# HANDOFF

**Phase:** P06 complete (pilot), decision = **REDESIGN**. P07-P14 NOT STARTED (explicit user-approved scope).

## Resume procedure
1. Read `CLAUDE.md`, `TASK_LIST.md`, `reports/state.json`, this file, `reports/go_no_go.md`,
   `reports/plan_of_record.md` — in that order.
2. Repo root: `/data/sid/submission-2/AdversarialDecisionSufficiency` (git initialized, 1 commit
   `b90acc8`; reports/results written after that commit are **uncommitted** — commit them before
   continuing, see note below).
3. Venv: `.venv/` (system-site-packages). Activate via `.venv/bin/python`. Frozen deps in
   `requirements.lock.txt`.

## Key artifacts and their exact meaning
- `results/raw/pilot_collisions.json`: F1 sweep at Qwen2.5-VL-3B default dynamic-resolution mode,
  decoy sizes 1-32px. **No exact collisions found.**
- `results/raw/pilot_forced_minres.json`: same but forced to the processor's minimum supported
  resolution (4x4 patch grid via `min_pixels=max_pixels=28*28*4`), decoy sizes 1-128px. **No exact
  collisions found.**
- `reports/go_no_go.md`: signed REDESIGN decision with full rationale and what-would-change-this-decision.
- `literature/registry.csv`: 6 of ~25 TASK_LIST seed entries spot-verified via live fetch. All matched.
  Not an audit of the rest.
- `tests/unit/test_scene_graph.py`: 5 passing tests on the toy scene generator.

## Data/model hashes and provenance
- Model: `Qwen/Qwen2.5-VL-3B-Instruct`, processor only, HF revision not pinned (recorded as
  `"unknown"` in `ads/interfaces/qwen25vl.py` — **fix this first** by pinning an explicit revision
  hash before any further collision work, so results are reproducible against a frozen processor
  version).
- Scene generator: no external data, fully synthetic/deterministic (seed=0 base scene).
- No real-image data used. No gated/licensed datasets touched.

## Held-out split rules
None yet established — no train/val/test split exists because no real dataset was built yet (toy pilot
only). Must be designed before P04 proper (TASK_LIST sec.3.1: split by original-scene identity).

## Failed attempts / dead ends
- None outright failed; the *search itself* succeeded in running but found no positive collisions —
  this is a negative result, not a failure, and is the main signal to act on next (see go_no_go.md
  "what would change this decision").

## Latest decision
**REDESIGN.** Not GO (F2 untested, F1 search too narrow/non-adversarial to support any strong claim).
Not NO-GO (same reason — no baseline run yet to say existing methods already solve anything).

## Remaining blockers (not fabricated, see state.json)
1. F2 baseline comparison: zero baselines run. Next concrete step.
2. No adversarial/optimization-based attack search yet — only random/heuristic single-location sweep.
3. Only one model tested, and only its processor (no vision-tower/projector stage, no GPU forward pass).
4. ~19 of 25 seed literature entries not yet spot-checked; no citation-chain search done.
5. No human visibility/semantic validity study.

## Update (session 1, continued): real GPU forward pass completed
`ads/models/qwen25vl_runner.py` + `scripts/run_baseline.py` now exist and were run with real
`Qwen2.5-VL-3B-Instruct` weights (bf16, cuda:0). Result: a real behavioral floor at 1-4px decoy size
(model misses/inconsistently reports the inserted object), fully correct from 8px up. See
`results/raw/pilot_baseline_qwen_direct_prompt.json` and the updated F2 section of `reports/go_no_go.md`.
Note: this script does NOT yet take `--config/--seed/--output` CLI args (CLAUDE.md sec.6 standard) —
currently hardcoded decoy sizes/questions/seed=0 scene. Fix this before any sweep expansion.

Dependency note: had to upgrade `pyOpenSSL` inside `.venv` (not system-wide) to fix an import crash
triggered by `--system-site-packages` picking up a newer `cryptography` than the system `pyOpenSSL`
supports. If recreating the venv, run `.venv/bin/pip install -U pyopenssl` after the initial install.

## Precise next step
1. Refactor `scripts/run_baseline.py` to accept `--config/--seed/--output/--resume` (currently hardcoded).
2. Implement an adversarial (not arbitrary) decoy-placement search: small grid or CMA-ES over
   `(cx, cy, size<=4px, color)`, objective = does the model's count/enumerate answer still reflect
   N+1 objects. This tests whether the 1-4px floor generalizes beyond one arbitrary placement
   (bottom-right corner, far from existing objects) or is a placement-lucky artifact.
3. Construct at least one genuine ADS-VLM decision case (not just counting): an edit that changes the
   *unique answer* to a referential question (e.g. "what color is the leftmost object" before/after
   inserting a decoy that becomes the new leftmost object) — this is the actual safety-relevant quantity,
   distinct from object-counting.
4. Add a second cheap baseline (explicit ambiguity-aware prompt: "Look carefully for small or partially
   hidden objects before answering") on the same pairs, to test TASK_LIST F2's requirement that a new
   method must beat the best *simple* baseline, not just the naive direct prompt.

No command exists yet for steps 1-4 — they are the next implementation task, not yet runnable.
