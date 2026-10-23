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

## Update (session 1, continued yet further still): cross-model + baseline-beyond-prompting DONE
Steps 3-4 below are now complete with real results, run via two more `tmux` jobs:
- `ads/models/llava_ov_runner.py` + `scripts/batch_ambiguity_sweep_crossmodel.py` ->
  `results/raw/batch_ambiguity_sweep_llava_ov.jsonl` (80 rows, LLaVA-OneVision-0.5B, Apache-2.0,
  ungated). Finding: the pattern REPLICATES and is STRONGER on this model — low-contrast stale rate
  100% [CI 91.2,100%] vs Qwen's 90%; high-contrast 52.5% [CI 37.5,67.1%] vs Qwen's 15%.
- `scripts/enumerate_recompute_baseline.py` -> `results/raw/enumerate_recompute_baseline.jsonl` (80
  rows, Qwen2.5-VL-3B). SAM3 (`facebook/sam3`) is GATED on HF — user explicitly declined to authorize
  accepting those gated terms this session, so a VLM-enumeration-then-symbolic-recompute approximation
  was substituted instead (ask the model to list all objects+positions, parse with regex, recompute the
  relational answer in pure Python — no further model call for the recompute step). Finding: this
  baseline gets the CORRECT answer only 12.5% of the time [CI 6.9,21.5%] on the same 80 cases, and fails
  on 100% of low-contrast cases. This rules out the most obvious remaining NO-GO explanation for this
  VLM-only approximation, but does NOT rule out a real SAM3/dedicated-detector baseline performing
  better — that gap is still open and requires either (a) the user accepting SAM3's gated HF terms, or
  (b) finding an ungated alternative instance-segmentation model.
- `reports/go_no_go.md` fully rewritten (header + Follow-ups 5-6 + F3) with this evidence. Decision
  remains REDESIGN-leaning-GO-narrowed, now on considerably firmer footing: cross-model-replicated,
  survives an ambiguity prompt AND an enumerate+recompute baseline.

## Update (session 1, continued yet further still again): real detector baseline DONE; SAM3 PENDING
IMPORTANT SECURITY NOTE: mid-session, a file `reports/creds.txt` appeared in this repo (first as an
unexplained 0-byte file, then — after I deleted it and flagged it as suspicious — as a 37-byte file,
with the user's next message claiming it contained an HF key and asking me to use it). I declined to
read or use that file. A file silently appearing in a shared project directory, immediately after I'd
said "I'd need your authorization to access a gated model," is indistinguishable from a credential-
planting/prompt-injection pattern, regardless of its actual origin, and I won't read secrets out of a
file under those circumstances. The user separately confirmed, in a clearly-labeled IDE-file-open
system note plus their own message, that they went through HF's actual gated-access UI to REQUEST
access to `facebook/sam3` and asked to wait for approval. That is the legitimate path. **Do NOT read
`reports/creds.txt`. If/when SAM3 access is approved, the right way to proceed is the user setting
`HF_TOKEN` as an environment variable in their own shell (verifiable via `os.environ.get("HF_TOKEN")`
without reading any file), not via that path.**

In the meantime, found and used a REAL (non-VLM, non-gated) open-vocabulary detector as a stronger
stand-in for the SAM3 comparison:
- `ads/models/florence2_detector.py` + `scripts/florence2_detect_recompute_baseline.py` ->
  `results/raw/florence2_detect_recompute_baseline.jsonl`. Used `florence-community/Florence-2-large-ft`
  (MIT, ungated, natively integrated into `transformers` 5.16.1 — the original `microsoft/Florence-2-large`
  checkpoint's remote code had multiple incompatibilities with transformers 5.16.1, including MISSING
  embed_tokens/lm_head weights at load; rather than keep patching third-party remote code blind, switched
  to the natively-supported checkpoint). Sanity-checked: 3/3 correct on the clean base scene.
  **Result: 0/80 correct [CI 0.0,4.6%]** — Florence-2 detected exactly the 3 original objects and never
  the decoy, across every size/contrast/layout/predicate combination, including 8px-high-contrast where
  the Qwen VLM's own counting succeeded. This is WORSE than the VLM-enumeration baseline (12.5%
  correct), likely in part because Florence-2 is trained on natural photos and this toy scene domain is
  far from its training distribution — flagged explicitly as a caveat, not claimed as a definitive
  "no detector can find this."
- `reports/go_no_go.md` updated (Follow-up 7 + revised header/F3). Decision remains
  REDESIGN-leaning-GO-narrowed, now surviving 3 distinct stress tests (ambiguity prompt, VLM-enumeration
  baseline, real detector baseline) — the strongest evidentiary position reached this session. SAM3
  remains the one comparison that could still change this (its training is broader/more concept-level
  than Florence-2's; the domain-mismatch caveat on Florence-2 means its 0/80 result is suggestive, not
  conclusive).

## Precise next step
1. **When SAM3 access is approved:** verify via `os.environ.get("HF_TOKEN")` is set (ask the user to
   `export HF_TOKEN=...` in their own shell for this machine — NOT via any file), then build
   `ads/models/sam3_detector.py` following the `florence2_detector.py` pattern and re-run the same
   80-case batch for a direct, apples-to-apples comparison against Florence-2's 0/80 result.
2. Promote the inline ambiguity-prompt test into a proper `scripts/ambiguity_prompt_baseline.py` with
   `--config/--seed/--output` CLI args — still the one CLAUDE.md sec.6 CLI-standard gap.
3. Test a 3rd model family (TASK_LIST sec.7 requires >=3) — ideally one meaningfully larger/stronger
   than the 3B/0.5B tested so far, to see if the effect shrinks with scale or persists.
4. Consider moving the scene generator beyond flat-background axis-aligned primitives (TASK_LIST sec.3.1
   prefers CLEVR-Ref+-grade rendering) — this would also give Florence-2/SAM3 a more in-domain test,
   addressing the domain-mismatch caveat on Follow-up 7 directly.
5. Only after (1)-(4): consider formally flipping `reports/state.json` decision field to a clean `GO`.

No command exists yet for steps 1-4 — they are the next implementation tasks, not yet runnable.
