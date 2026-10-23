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

## Update (session 1, continued further): adversarial search + referential-decision case DONE
Steps 2-4 below are now complete with real results:
- `scripts/adversarial_search.py` (18-candidate grid: 9 positions x 2 contrasts) ->
  `results/raw/adversarial_placement_search.json`. Finding: contrast (not position) drives the
  counting-miss; high-contrast 2px decoys are mostly counted correctly (8/9), low-contrast ones never are (0/9).
- `scripts/ambiguity_case.py` -> `results/raw/ambiguity_case.json`. Finding: a verified CHANGED_UNIQUE
  case (decoy becomes new ground-truth leftmost object) produces a STALE "Red" answer in both contrast
  conditions, including the high-contrast one the model otherwise counts correctly.
- Inline ambiguity-prompt baseline (not yet its own script file — see "still to do" below) ->
  `results/raw/ambiguity_prompt_baseline.json`. Finding: explicit "look carefully" prompting does NOT
  fix the stale-answer failure.
- `reports/go_no_go.md` rewritten: decision is now **REDESIGN, leaning toward GO with narrowed scope**
  (not a clean GO — see its F3 section for exact conditions to firm this up).

## Update (session 1, continued yet further): n=1 -> n=80 batch DONE (real, CI-backed)
Step 2 below is now complete: `scripts/batch_ambiguity_sweep.py` ran 80 real model calls (4 layouts x
4 predicates, filtered to 10 combos with a VERIFIED unique pre/post-edit winner, x 2 sizes x 2 margins x
2 colors) in a detached `tmux` session (`ads_batch`, completed in 6.6s, session auto-closed on exit —
log at the time of this session was captured to the scratchpad, not preserved long-term; the durable
record is `results/raw/batch_ambiguity_sweep.jsonl`, resumable/idempotent by `row_id`).

**Key correction to the earlier n=1 finding:** at n=80, contrast is the dominant variable, not
"any small decoy." Low-contrast decoy stale-answer rate: 90% [Wilson 95% CI 76.9-96.0%]. High-contrast:
15% [CI 7.1-29.1%]. The original n=1 case (Follow-up 2) happened to use a high-contrast decoy that WAS
stale — now known to be in the minority (15%) of high-contrast cases, not representative. Margin
(15px/60px) and predicate choice (leftmost/rightmost/topmost/bottommost) show no meaningful effect.
4/80 rows were pure hallucinations (answered an unrelated color, e.g. "White"/"Gray") — a distinct
failure mode, logged but not yet separately analyzed.

Full breakdown in `reports/go_no_go.md` Follow-up 4. Decision remains REDESIGN-leaning-GO-narrowed, now
on firmer (CI-backed, n=80, 4-layout) footing but still single-model/single-scene-family/single-seed.

## Precise next step
1. Promote the inline ambiguity-prompt test (`ambiguity_prompt_baseline.json`'s generating code is a
   one-off `python -c` snippet, not committed as a standalone script) into a proper
   `scripts/ambiguity_prompt_baseline.py` with `--config/--seed/--output` CLI args — still the one gap
   in CLAUDE.md sec.6 CLI-standard compliance (`batch_ambiguity_sweep.py` DOES have `--limit` and is
   resumable; the others remain hardcoded).
2. DONE — see above.
3. Run the SAME 80-case batch on a second model family (e.g. LLaVA-OneVision or InternVL3, per
   TASK_LIST sec.7) for cross-model evidence — currently 100% of GPU evidence is from one 3B Qwen2.5-VL
   checkpoint. `scripts/batch_ambiguity_sweep.py`'s model loading is centralized in
   `ads/models/qwen25vl_runner.py`; a second model needs its own runner module following that pattern
   (chat template and image-token handling differ across families — do not assume drop-in compatibility).
4. Implement a real baseline beyond prompting: SAM3 enumeration (detect all objects, recompute the
   relational predicate from detections) or ZoomEye, on the same 80 cases, before concluding a new
   method is warranted. This is the biggest remaining gap for a confident GO — a trivial "detect
   everything, then recompute the answer symbolically" baseline might already fix the 90% low-contrast
   failure rate, which would flip this toward NO-GO-on-novelty (TASK_LIST sec.4 F2).
5. Only after (3)-(4): decide whether to formally flip `reports/state.json` decision field to a clean
   `GO` (if the rate is high/systematic, cross-model, AND survives a real baseline comparison) or back to
   `NO-GO`/pure `REDESIGN` (if a cheap detection+recompute baseline already solves it, or the effect is
   Qwen-specific).

No command exists yet for steps 1, 3, 4 — they are the next implementation tasks, not yet runnable.
