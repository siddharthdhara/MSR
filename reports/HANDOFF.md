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

## Update (session 1, continued yet further still again, yet again): REAL SAM3 RESULT IN — DECISION FLIPS
SAM3 access was approved by the user through HF's real gated-access flow and verified from THIS session
via `huggingface_hub.whoami()` returning the real account (`siddharthdhara17`) — NOT via `reports/creds.txt`,
which remains unread/unused (see the security note below for the full, cautious history of how access
was actually obtained, since it took several back-and-forth exchanges to get right).

**Security note, preserved for continuity:** a file `reports/creds.txt` appeared mid-session claiming to
contain an HF token; I declined to read or use it (full reasoning preserved in git history commit
`ef7b662` and earlier conversation). The user then went through the legitimate path: ran `hf auth login`
in their own terminal on this same machine, hit an `HF_TOKEN` env var that was shadowing it with an
invalid token, unset that, got a fresh token from huggingface.co/settings/tokens, logged in again, and
this time `hf auth whoami` / `huggingface_hub.whoami()` both confirmed a real logged-in session
(`siddharthdhara17`). That is the credential this session's SAM3 access actually used. `creds.txt`
is in `.gitignore` and was never read.

**Built `ads/models/sam3_detector.py` + `scripts/sam3_detect_recompute_baseline.py`**, mirroring the
Florence-2 baseline's structure exactly (same color-lookup, same recompute logic, same 80 cases) for
direct comparability. Sanity-checked: SAM3's "colored shape" concept prompt finds all 3 ground-truth
objects on the clean base scene (0.90-0.92 confidence), and — unlike Florence-2 — found the decoy
outright in 3 of 4 spot-checked conditions before the full batch ran.

**Result: 61/80 = 76.2% correct [CI 65.9,84.2%] overall; 100% correct on high-contrast (either size)
and on low-contrast-8px; only 5% correct (1/20) on the single hardest cell, low-contrast-2px.**

**This flips the decision.** TASK_LIST sec.4 F2 explicitly says: if SAM3 candidate enumeration already
fixes collisions, the project becomes a benchmark/evaluation study, not a new-method paper. SAM3 +
trivial symbolic recompute does fix it almost everywhere tested. `reports/go_no_go.md` header/F3 have
been rewritten to reflect this reversal plainly (previous version leaned toward GO; this one leans
toward NO-GO-on-novelty, pending one more check).

## Update (session 1, final): decisive boundary search DONE — formal decision is NO-GO
Ran `scripts/adversarial_search_sam3.py`: 56 real SAM3 calls, size 1-10px x 7 contrast levels
(background-identical to full-yellow), at the hardest layout/predicate combo already found, via a
sixth detached `tmux` session (`ads_sam3_adv`). **Result: detection rate 87.5% (42/48) once the one
degenerate background-identical cell (literally zero signal, not a real edit) is excluded.** All 6
remaining misses have detection score EXACTLY 0.0 (not near-threshold) and are confined to the
smallest sizes (1-3px) at the faintest contrasts. Scores rise smoothly and monotonically with size and
contrast — no hidden adversarial dead zone. This is the signature of a well-calibrated detector hitting
a genuine sensitivity floor, not an exploitable blind spot.

**Formal decision: `reports/state.json`'s `decision` field is now `"NO_GO"`.** Per CLAUDE.md sec.5's
own definition ("if only the known small-object/zoom phenomenon remains... preserve a rigorous
negative-result archive instead of writing unsupported CVPR claims") and TASK_LIST sec.4 F2's explicit
criterion, this is the correct, evidence-backed call, not a failure of the session. The honest framing
going forward is a documented negative result: SAM3 + a trivial symbolic recompute already solves the
great majority of this synthetic task, and the residual is explained by ordinary detection-sensitivity
limits.

## Update (session 1, LATEST): user pushed back on NO-GO, asked to pursue the dissociation finding
further. This led to finding and fixing a real bug, and a stronger, corrected GO-on-narrowed-claim.

1. Built `scripts/sam3_grounded_vlm_baseline.py`: set-of-marks grounding (real SAM3 boxes drawn on the
   image, VLM asked the same relational question). First pass: 31.1% correct even with the decoy
   correctly marked — looked like a strong standalone "reasoning gap" finding.
2. Built a cleaner, same-question controlled ablation (`scripts/grounding_ablation.py`) specifically to
   address go_no_go.md's own stated gap ("a cleaner matched ablation"). First run ALSO showed grounding
   hurting badly, but spot-checking found a real bug: the SAM3-box marker color (255,0,0, i.e. red) is
   the SAME as the scene's own "red" object color, and drawing a red box anywhere on the image flipped
   some correct answers to "Red" — independent of marking correctness or question wording. Fixed
   `MARK_COLOR` to magenta (255,0,255) in `scripts/sam3_grounded_vlm_baseline.py` (imported by
   `grounding_ablation.py`). Added `tests/unit/test_draw_marks.py` as a permanent regression guard.
3. Reran the full 80-case ablation with the fix. **The qualitative finding survived, with clean,
   trustworthy numbers:** on cases where SAM3 correctly marked the decoy, ungrounded accuracy is
   55.7% overall / 85.0% high-contrast; grounded accuracy is 36.1% overall / 55.0% high-contrast — a
   significant regression (McNemar p=0.0018 on high-contrast, 13 cases flipped correct->wrong vs 1 the
   other way). Low-contrast cases stay at a 0% floor regardless of grounding.
4. Updated `reports/go_no_go.md` (added Follow-up 11, explicitly marked Follow-up 10's original numbers
   as superseded-but-kept-for-transparency, revised the header and F3 decision), `reports/state.json`
   (decision field updated to reflect the clean, corrected finding).

**Current state: GO on a narrower, reframed claim** — grounding a VLM with correct explicit detections
does not fix, and on easier (high-contrast) cases actively worsens, its relational-reasoning accuracy.
This is a real, bug-fixed, statistically significant, surprising result; a meaningfully stronger paper
candidate than the project's starting hypothesis, though still short of full CVPR-level evidence.

## Update (session 1, LATEST): mechanism investigation + cross-model check DONE

1. `scripts/mark_density_ablation.py`: 4 conditions (NONE/DECOY_ONLY/OTHERS_ONLY/ALL) on the 61 cases
   where SAM3 found all 4 objects. **Result: marking the TARGET alone (DECOY_ONLY) is the strongest
   single cause of the regression (p=0.00012), stronger than marking everything.** This rules out
   "irrelevant marks cause generic visual clutter" as the main mechanism — the effect is specifically
   tied to marking the correct answer. A single exploratory spot-check (not part of the main 244-row
   result) suggested an unexplained-visual-artifact component may also matter, but doesn't account for
   the full effect since the main result already includes a mark-explanation sentence throughout.
2. `scripts/grounding_ablation_crossmodel.py`: identical 80-case ablation on LLaVA-OneVision-0.5B.
   **Result: the DIRECTION replicates (47.5% -> 30.0% high-contrast) but does NOT reach independent
   statistical significance at this sample size (p=0.118, vs Qwen's p=0.0018).** Reported honestly as
   "directionally consistent, not confirmed" — do not claim full cross-model generality from this.
3. Updated `reports/go_no_go.md` (Follow-ups 12-13), `reports/state.json` accordingly.

## Update (session 1, LATEST): both open questions from the previous update RESOLVED

User said "do it" to both remaining steps. Both are now done with clean, decisive results:

1. **Cross-model significance, resolved.** Added 4 new, genuinely distinct base layouts (L4-L7 in
   `ads/scene_graph/layouts.py` — real new object arrangements, not re-seeds, since `make_layout_scene`
   doesn't vary position by seed). Valid combos went 10 -> 26, SAM3-found-decoy subset n=61 -> n=157
   per model. Reran both `grounding_ablation.py` and `grounding_ablation_crossmodel.py` (resumable,
   only new combos computed). **LLaVA-OneVision-0.5B now reaches p=3.4e-5 on high-contrast** (vs the
   earlier non-significant p=0.118 at n=61) — alongside Qwen2.5-VL-3B's p=3.7e-8. The effect is
   confirmed cross-model with strong statistical support on both families. Original n=80/61 result
   files preserved as `results/raw/*_n80_original.jsonl` for comparison.
2. **Mechanism, resolved.** Built `scripts/mark_style_ablation.py`: 5 marker styles (no marker;
   box+label; box, no label; thin box; non-overlapping arrow pointer), marking ONLY the decoy (the
   strongest-effect condition from the earlier mark-density ablation), 305 real model calls.
   **Result: all 3 styles where the marker overlaps the object's rendered boundary hurt by nearly
   identical amounts (47.5-52.5% vs NONE's 85.0%, p<0.0003 each); the non-overlapping arrow is
   statistically indistinguishable from no marker (77.5%, p=0.375) and significantly better than the
   overlapping box directly (p=0.00098).** The mechanism is pinned down: it's specifically about the
   marker OVERLAPPING the object's visual boundary, not proximity, labeling, or "being told this is
   relevant." A non-overlapping pointer largely avoids the effect.
3. Updated `reports/go_no_go.md` (Follow-ups 14-15), `reports/state.json`.

**Current state: GO on the narrowed claim, now cross-model-confirmed (2 families, strong stats on
both) AND with a clean, falsifiable behavioral mechanism (overlap causes it, proximity/labeling
doesn't).** This is a substantially more complete result than at the start of this continuation —
real statistical resolution on both previously-open questions, not partial progress.

## Precise next step
1. A 3rd model family would push past TASK_LIST's minimum and further de-risk the cross-model claim,
   though 2 families with strong stats already clears a reasonable bar.
2. Deeper mechanism: WHY does overlap specifically disrupt recognition (vision-encoder edge-feature
   interference? attention competition?) — this would need activation-level analysis (e.g. attention
   map visualization), not attempted this session. Would meaningfully strengthen a paper but is not
   required to report the current, real, behavioral finding honestly.
3. Update `reports/final_report.md` to include Follow-ups 14-15 (currently reflects only through
   Follow-up 13).
4. Promote remaining hardcoded scripts to accept `--config/--seed/--output` CLI args (CLAUDE.md sec.6
   standard, still not fully met) — lowest priority.

No command exists yet for steps 1-2 and 4 — they are the next implementation tasks, not yet runnable.

## Update (session 1, LATEST): user asked for a "full blown paper" with ALL 2024-2026 baselines/models/
## datasets/ablations. A real paper was written and compiled; the full requested scope was NOT met,
## and this gap is explicit, not hidden.

User's literal request: "do all the experiments needed, fill all tables... all baselines relevant from
2024-2026, all models, all datasets relevant to this, all ablations need to be there." I pushed back
explicitly: that scope (≈15 baseline methods, each requiring its own repo/dependency debugging; multiple
real datasets; the full A01-A24 matrix) is realistically weeks of work, and "multi-day background runs"
does not solve this because I do not persist as a supervising process across turns — unattended jobs for
15 different unfamiliar codebases would fail in 15 different ways with nobody to notice. User agreed to:
write the honest paper now on what's actually proven, and add 2-4 more real baselines live in-session if
time permits.

**What actually got done:**
- Downloaded and verified the REAL CVPR 2026 author-kit LaTeX template (github.com/cvpr-org/author-kit).
- Built `scripts/aggregate.py` (every number in the paper traces to `results/raw/*.json(l)` via this
  script -> `results/aggregated/*.json` + `results/tables/*.tex`; CLAUDE.md sec.3 provenance requirement)
  and `scripts/make_figures.py` (4 real vector-PDF figures from the same aggregated data).
- Found and fixed 3 real bugs while building the aggregation pipeline: (1) a logic bug conflating "not
  stale" with "correct" in the main-baselines table (these are different fields; fixed to use the
  correct one); (2) unescaped `%` characters in generated LaTeX (comments out the rest of each table
  row — real, would have silently truncated every data row); (3) unescaped `_` in condition/style names
  (LaTeX subscript operator outside math mode — real compile errors, not typos in prose).
- Verified citations for every work cited (SAM3, Florence-2, Qwen2.5-VL, LLaVA-OneVision, Set-of-Mark
  prompting) via live lookup, same discipline as the earlier literature spot-check.
- Wrote `paper/main.tex` (10 sections: abstract, intro, related work, problem setup, benchmark
  construction, F1 exact-collision results, SAM3 baseline audit, grounding ablation, mechanism ablation,
  limitations/ethics/reproducibility, conclusion) and `paper/supplement.tex` (base layout table,
  reproduction commands, environment). Both compile cleanly with `pdflatex`+`bibtex`, zero undefined
  references or citations, after fixing table-width/overflow issues found by actually rendering and
  visually inspecting every page (not just checking for a successful compile).
- **The paper is internally honest about its own scope gap**: Section 2 (Related Work) explicitly lists
  the methods from the original seed list (AdaptVision, DeepEyes, Q-Zoom, BCEA, LensVLM, RACQUET,
  Ref-Adv, VQ-FocusAmbiguity/ClearVQA, RIO-Bench, EVICT) that were NOT verified or included, and says so
  plainly rather than citing them as if compared against. Section 9 (Limitations) states only 2 of 3+
  model families and 1 detector were evaluated, no 3rd-party baseline beyond Florence-2/SAM3 was run,
  and the literature audit is incomplete.

**What was explicitly NOT done (the gap between the request and reality):**
- No ZoomEye, V*, ActiveScope, or any other published active-vision method was actually run against our
  benchmark, despite being named as a next step in the plan agreed with the user. Session time went to
  building the paper infrastructure (aggregation/figures/template) and fixing real bugs in it instead.
  This is a real, acknowledged shortfall against the user's explicit ask, not an oversight to hide.
- No additional datasets beyond the one synthetic scene generator built in this project.
- No A01-A24 ablation matrix (TASK_LIST's full specification) -- only the ablations this project's own
  investigation actually produced (mark-density, mark-style, SAM3 boundary search).
- No 3rd model family.

## Precise next step
1. If continuing toward the originally-requested scope: pick ONE of {ZoomEye, V*} (both have public
   checkpoints per `literature/registry.csv`) and get it actually running against the same 208-case
   benchmark, following the same pattern as `ads/models/sam3_detector.py` (verify checkpoint/license,
   smoke-test on the clean scene before trusting it on the real benchmark). Add its row to
   `scripts/aggregate.py`'s `table_main_baselines()` and reference it in `paper/sec/6_sam3.tex` or a new
   section -- do not add a citation-only mention without an actual run.
2. A 3rd model family (same priority as before).
3. Rebuild `paper/main.pdf`/`supplement.pdf` (`pdflatex main; bibtex main; pdflatex main; pdflatex main`
   from `paper/`) after any change to `scripts/aggregate.py` or the `.tex` sources -- the PDFs are
   committed binaries, not auto-rebuilt, so a future session must recompile explicitly if sources change.

Exact commands:
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python scripts/aggregate.py && .venv/bin/python scripts/make_figures.py
cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode supplement.tex && pdflatex -interaction=nonstopmode supplement.tex
```

## Update (2026-10-24, same-day deadline session, 15:44-18:20 IST / 10:14-12:50 UTC): ZoomEye baseline
## added under a hard 11:50 PM IST deadline. Real progress against the "all baselines" gap; still not
## the full requested scope.

User, same session as the paper-writing one above: "do how much ever can be done by 11:50 tonight, then
we continue tmr." Confirmed deadline is 11:50 PM IST (18:20 UTC). Used the ~2h15m window to close exactly
one item from the explicitly-acknowledged gap list (the previous HANDOFF entry's "what was NOT done"
section): get one more real published method running against the benchmark.

**Why ZoomEye, not V* or ActiveScope:** ZoomEye's registry entry (`literature/registry.csv`) noted it
"supports Qwen2.5-VL" directly -- meaning it could reuse the EXACT checkpoint already cached and working
in this project (`Qwen/Qwen2.5-VL-3B-Instruct`), rather than needing a separate model download and a
fresh smoke-test cycle. Under a 2-hour budget, this was the highest-expected-value choice. V* uses a
dedicated trained LLaVA-based visual-search checkpoint (`craigwu/seal_vqa_7b`/`seal_vsm_7b`) that would
need its own download+smoke-test; ActiveScope builds on ZoomEye's own answer stage per the registry note,
so ZoomEye was also the more foundational choice to get working first.

**What happened (full detail in `reports/go_no_go.md` Follow-up 16):**
- Cloned ZoomEye (github.com/om-ai-lab/ZoomEye) to a scratch directory. Did NOT run its own
  `pip install -e .` (pins torch==2.6.0, would have broken this project's working torch 2.7.0 env).
  Vendored 6 files into `ads/models/vendor_zoomeye/`, rewrote imports into this project's namespace,
  patched `flash_attention_2` -> `sdpa` (flash-attn not installed, judged too time-risky to build from
  source under the deadline), and stubbed an unused LLaVA-only import path (never instantiated).
- Built `ads/models/zoomeye_runner.py` + `scripts/zoomeye_baseline.py` (same resumable JSONL pattern as
  every other baseline script in this project).
- Smoke-tested on a clean scene (correct answer) and one decoy case (correct answer) before committing
  to the full run.
- Ran the full 208-case batch via `tmux` (session `ads_zoomeye`) + `Monitor`; completed in ~13 minutes
  wall-clock, **zero errors across all 208 calls**.
- **Result: 72.1% correct on high-contrast cases [n=104], 0.0% on low-contrast cases [n=104]** -- the
  same qualitative floor as every other method tested. On the matched 80-case subset, ZoomEye's overall
  rate (36.2%) does not beat the raw direct-prompt baseline's overall rate on the same subset (42.5%).
- Added `table_zoomeye()` to `scripts/aggregate.py`, regenerated figures, added a new paragraph +
  table to `paper/sec/6_sam3.tex`, updated the abstract and limitations, recompiled `main.pdf` (now 11
  pages) and `supplement.pdf` cleanly (0 undefined refs/citations).

**Honest accounting against the user's literal "all baselines/models/datasets/ablations" request:**
ONE more real baseline is now in the paper (ZoomEye), bringing the total to 6 real, independently-run
methods (direct prompt, ambiguity prompt, VLM-enumerate-recompute, Florence-2, SAM3, ZoomEye). This is
real progress, not cosmetic -- but it is still not "all baselines relevant from 2024-2026" (the seed
list in `literature/registry.csv` has ~15 entries; 9 remain unverified/unrun: AdaptVision, DeepEyes,
Q-Zoom, BCEA, LensVLM, ActiveScope, RACQUET, Ref-Adv, GREx/ReLA, VQ-FocusAmbiguity/ClearVQA, RIO-Bench,
EVICT -- some of these are datasets or diagnostic works, not models, per the registry's own
`applicability` column, but several are real candidate baselines not yet attempted). Still only 2 model
families, 1 real detector (SAM3) plus 1 domain-mismatched one (Florence-2), and no A01-A24 ablation
matrix. The paper's own Related Work and Limitations sections state this explicitly -- this HANDOFF
entry is the internal, more detailed version of the same honesty.

## Precise next step for tomorrow's session
1. **If continuing to add baselines**: V* (github.com/penghao-wu/vstar, MIT license, checkpoints
   `craigwu/seal_vqa_7b`/`seal_vsm_7b` on HF) is the next-best candidate -- verified real, public,
   with code, in `literature/registry.csv`. Follow the exact same pattern as
   `ads/models/zoomeye_runner.py`: check the real repo structure first (do not assume the demo script
   works as documented -- ZoomEye's `demo.py` needed one undocumented fix, a local snapshot directory
   path instead of a bare HF repo ID), smoke-test on 1-2 cases before committing to a full 208-case run.
2. **If pursuing cross-model breadth instead**: a 3rd VLM family (TASK_LIST sec.7's >=3 target; currently
   at 2) for the grounding-overlap mechanism finding specifically, which is the paper's actual positive
   contribution and the one most worth strengthening further.
3. **If pursuing mechanism depth instead**: activation/attention-map analysis of WHY marker-object
   overlap disrupts recognition (Section 8/Follow-up 15's open question) -- this would need a documented
   method for extracting attention weights from Qwen2.5-VL-3B's vision encoder, not yet attempted.
4. Any of (1)-(3): after adding results, ALWAYS rerun `scripts/aggregate.py` + `scripts/make_figures.py`
   + the full `pdflatex`/`bibtex` recompile sequence above, and visually inspect the rendered PDF pages
   (not just check for a clean compile) before considering the addition done -- this caught 3 real bugs
   (LaTeX escaping, a wrong-field logic error, table overflow) earlier this session that a compile-only
   check would have missed.

No command exists yet for steps 1-3 — they are the next implementation tasks, not yet runnable.

## V* feasibility check (2026-10-24, ~16:10 UTC): BLOCKED, not attempted further
Cloned github.com/penghao-wu/vstar (MIT). Verified hard blockers, no V* code was run or committed:
- requirements pin torch==2.1.1 / transformers==4.31.0 / numpy==1.24.2; only Python 3.12 exists on this
  host and `pip download torch==2.1.1` finds no cp312 wheel (earliest available: 2.2.0).
- GPU is RTX PRO 6000 Blackwell (sm_120); this env's torch 2.7.0+cu128 lists sm_120, torch 2.1.1
  (cu118/cu121) cannot run on it regardless.
- V* bundles its own LLaVA-Llama / SAM-style prompt encoder / OwlViT code (VisualSearch/model/*) written
  against transformers 4.31. A separate old venv is impossible, so the only path is PORTING that code
  to torch 2.7 + transformers 5.x (multi-hour interactive debugging; tmux cannot help, it only keeps
  already-working jobs alive).
Options for tomorrow: (a) port V* in a live session, (b) try a candidate baseline whose code targets
modern transformers (check ActiveScope: configs for Qwen3-VL / InternVL2.5, built on ZoomEye's answer
stage, so the ZoomEye integration may be reusable), (c) 3rd VLM family, (d) activation-level mechanism work.
Option (b) is the recommended next step. Note ZoomEye upstream has no LICENSE; ActiveScope license unchecked.

## Update (2026-10-24 ~16:25 UTC): ActiveScope baseline DONE (replaces the V* attempt)
- Cloned jasmine-ww/ActiveScope (no LICENSE -> vendored copy in ads/models/vendor_activescope/, git-ignored;
  .venv_as also git-ignored). Backbone: Qwen3-VL-4B-Instruct downloaded (8.9 GB, ungated).
- Calls the repo's own per-image functions in-process (stage1 `target_iterate_attention_qwen2_5`, stage2
  `ZoomModelQwenVL.free_form_using_bbox`) via `ads/models/activescope_runner.py`; matched direct baseline =
  same model, `free_form_using_bbox(img, q, [])`.
- Env recipe for `.venv_as` (python3 -m venv --system-site-packages): transformers==4.57.1,
  huggingface-hub<1.0, accelerate==1.15.0, pyopenssl upgraded (system pyOpenSSL/cryptography clash),
  spacy+en_core_web_sm, qwen-vl-utils. decord stubbed (no py3.12 wheel).
- Result: see go_no_go.md Follow-up 17 and paper Sec. 6 (Table 4). paper recompiled clean (11 pages).
- Still NOT done vs. the original ask: V* (needs porting to torch 2.7/transformers 5), AdaptVision, DeepEyes,
  Q-Zoom, BCEA, LensVLM etc.; 3rd VLM family; A01-A24; activation-level mechanism analysis.
- Caveat to fix: ActiveScope result is on a different backbone than the main Qwen2.5-VL experiments; the
  marker-overlap ablations were NOT rerun on Qwen3-VL. A natural next step is running grounding_ablation
  on Qwen3-VL-4B (a 3rd VLM family for the main finding) using .venv_as.

## Update (2026-10-24 ~16:55 UTC): DeepEyes-7B baseline DONE
- `ads/models/deepeyes_runner.py` re-implements the DeepEyes visual_toolbox_v2 rollout (system/user prompts copied to
  `ads/models/deepeyes_prompts.json`, Apache-2.0) with HF greedy generation; stop strings `</tool_call>`, `</answer>`
  (without them the model emits junk after the tool call). Checkpoint ChenShawn/DeepEyes-7B (16.7 GB) in HF cache.
- `scripts/deepeyes_baseline.py` -> `results/raw/deepeyes_baseline.jsonl` (208 rows, 0 errors, main .venv).
- Result: high-contrast 87.5% vs Qwen2.5-VL-3B direct 84.6% (10 vs 7 discordant, McNemar p=0.63); low-contrast 0%;
  tool-call rate 50.5%; 8px 52/52, 2px 39/52. 7B vs 3B so descriptive only. Paper Sec.6 Table 5.
- Bib: DeepEyes authors taken from the ICLR 2026 proceedings page (arXiv lists one extra author); my first
  draft from memory had a wrong first name ("Michael"), caught by checking the primary source.
- Baselines now in paper: direct, ambiguity (n=2), VLM-enumerate, Florence-2, SAM3, ZoomEye, ActiveScope, DeepEyes.
- NOT done: V* (blocked, needs porting), AdaptVision (Apache-2.0, pins transformers 4.51; needs model download),
  Q-Zoom, BCEA, LensVLM, Entropy-Gradient Grounding (github.com/merci00001/entropy-gradient-grounding, no license),
  3rd VLM family for the marker-overlap finding, A01-A24, activation-level mechanism.

## Update (2026-10-25 ~05:00 UTC): V*, AdaptVision, Q-Zoom, Visual Funnel DONE (+ earlier ZoomEye/ActiveScope/DeepEyes)
All on the same 208 cases, 0 errors each. Unified table: results/aggregated/table_all_methods.json, paper Table 6.
- V* (MIT, vendored in ads/models/vendor_vstar): new env .venv_vstar = `uv venv --python 3.10` (uv fetches py3.10) + torch 2.7.0+cu128 +
  transformers 4.31.0 etc. This solved the earlier "no py3.12 wheel / Blackwell" blocker. Default pipeline: search never triggered, 0/208 correct.
  --force-search variant (target "<predicate> object"): 5/208. Models craigwu/seal_vqa_7b, seal_vsm_7b, owlvit-base-patch16, clip-vit-large-patch14.
- AdaptVision-7B (Apache): HF re-implementation of repo loop (downsample x2, bbox x2, max 2 rounds), 0 tool calls, 60/104 high-contrast.
- Q-Zoom (Apache, qwen_src vendored in ads/models/vendor_qzoom): .venv_qz (py3.10, transformers 4.51.3); ROI on 90/104 vs off 86/104 (p=0.34).
- Visual Funnel (no license; vendor dir git-ignored): .venv_as, attn_implementation=eager; 74/104 vs its own original 83/104 (p=0.004).
- Pattern: none beats its matched control; ZoomEye, Visual Funnel, ActiveScope significantly worse; all 0/104 on low-contrast.
- NOT run: Entropy-Gradient Grounding (code is LLaVA-only, torch 2.1.2 pin, no license; feasible in .venv_vstar-like env, not attempted),
  BCEA (no code link found), LensVLM (rendered-text specific), ZoomEarth (geospatial). Main marker-overlap finding still on 2 VLM families
  (a 3rd family, e.g. Qwen3-VL-4B via .venv_as, is the natural next experiment). A01-A24 and activation-level analysis not done.
- Envs are git-ignored: .venv_as .venv_vstar .venv_qz (recipes in this file and in each runner docstring).

## Update (2026-10-25): Entropy-Gradient Grounding DONE
- `.venv_egg` (py3.10, torch 2.7.0+cu128, transformers 4.37.2); official code vendored git-ignored at `ads/models/vendor_egg/` (no license; 2 local fixes in LOCAL_PATCHES.md: upstream SyntaxError refine.py:194, unused undefined import). Wrapper `ads/models/egg_runner.py`, script `scripts/egg_baseline.py` -> `results/raw/egg_baseline.jsonl` (208 rows, 0 errors). Checkpoint liuhaotian/llava-v1.6-mistral-7b, official default args.
- Result: EGG 72/208 vs same-weights direct 26/208 (47 vs 1 discordant, p=3.5e-13); all gain on high-contrast (26->72 of 104); low-contrast 0/104. Still below Qwen2.5-VL-3B direct (84.6% HC). First published method that beats its matched control; paper text updated (abstract, Sec 6, limitations; 13 pages).
- Remaining not run: BCEA (no code found), LensVLM (rendered-text), ZoomEarth (geospatial). Next: 3rd VLM family for marker-overlap finding, activation-level mechanism, A01-A24.

## HANDOFF 2026-10-25 (late) -- paper rewrite + final data collection (read this first)

**Paper**: `paper/main.tex` (new title "Marking the Referent Backfires: Visual Markers Erase Small Objects in Vision-Language Models"), sections in `paper/sec/`, supplement `paper/supplement.tex` + `paper/sec/s*.tex`. EVERY number in the prose is a macro `\num{key}` defined in `paper/numbers.tex`, generated by `scripts/make_macros.py` from `results/aggregated/*.json`. Never type numbers by hand; rerun the analysis chain then make_macros. A literal `??` in the PDF = missing macro key. Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main` (same for supplement). Current main.pdf = 10 pages including references; body ~8.3 pages (CVPR limit: 8 pages body + references) -> trim ~0.4 page.

**Analysis chain (rerun in this order after data change)**: `analyze_marker_study.py`, `marker_geometry.py`, `analyze_adsscale.py`, `geometry_law.py`, `analyze_mechanism.py`, `analyze_mechanism_multi.py` (slow, big pickles), `analyze_ablations.py`, `analyze_realworld.py`, `make_audit.py`, `make_registry.py`, `make_qualitative.py`, `make_qualitative_methods.py`, then `make_macros.py`. Raw data: `results/raw/{marker_study,adsscale,adsscale_ext,mechanism,ablations,realworld,realworld_fixedpx,*_baseline.jsonl}`.

**Unfinished jobs** (resumable; `scripts/resume_all.sh` relaunches all of them in tmux with an OOM-retry wrapper `scripts/retry.sh`; GPU is shared and OOMs are expected): real-image transfer for internvl3_8b (COCO ~5.2k/5.4k) and llavaov_7b (TreeBench 2073/3645, COCO 0/5400); fixedpx study for qwen3vl_4b, internvl3_8b, qwen25vl_7b (targets: V*Bench 3820 rows, TreeBench 8100, COCO 9000 each); Mini-o3 baseline (129/208). After they finish: rerun the chain above. If a model cannot finish, drop it from the real-image/fixedpx tables (analyze_realworld.py already requires >=97% of questions) and list it as incomplete in sec/11_limits.tex.

**Known issues / TODO before submission**
1. Page limit: body must be <= 8 pages; trim sec/10_ablations, sec/5_audit, figures widths.
2. Re-read every sentence against the regenerated numbers (the prose has data-dependent claims: sec/6_markers, 7_mechanism, 8_real, 9_fixes, 12_conclusion, 0_abstract). Check in particular: Fig. 1 caption fraction (macro fig1.frac is hard-coded 58% in make_macros.py), "seven larger models" wording, the placement rule thresholds (Algorithm in sec/9_fixes.tex are rounded from the fixed-pixel study; update once all fixedpx models finish), claim that text coordinates help only Qwen models.
3. Check `supplement.pdf` builds (one-column after \onecolumn) and that all main-text "supplement" pointers exist.
4. Licence audit before commit: vendor dirs without LICENSE are git-ignored (zoomeye, activescope, visual_funnel, egg, vicrop, cof, rap); `git status` must not show .venv*, creds, or unlicensed vendor code. NEVER read `reports/creds.txt` or any token file.
5. Update `reports/state.json`, `reports/daily_log.md`, `literature/baseline_registry.csv` statuses (still stale for many rows) and commit.

**Key findings (all numbers in results/aggregated/*.json)**: markers within ~6px of a 4px referent collapse accuracy in all 9 VLMs (Holm-sig 9/9); 16px referents mostly unaffected for larger models; two failure modes (stale answer vs naming the marker's colour: Qwen3-VL ~80%); size in token cells predicts harm (AUC 0.81; +distance 0.84) but the law does not transfer quantitatively to real images; activation patching on 3 architectures localizes to the 3x3 decoy tokens; V*Bench edge-box costs 12-24 pts; fixed-pixel resizing reproduces size dependence on COCO/V*Bench (TreeBench ~0); text coordinates recover accuracy for Qwen models only; gaps up to 96px and dual view/arrow do not restore accuracy; audit of 23 published methods: 4 sig better than own control (EGG, DeepEyes-7B, HiDe, Chain-of-Spot), 6 sig worse (ZoomEye, ActiveScope, Visual Funnel, DyFo, Graph-of-Mark, partial Mini-o3), none solves near-background decoys (0/104 for all).

**Honesty rules (CLAUDE.md)**: no invented results/citations; negative results stay; all counts from recorded files.

## FINAL STATE 2026-10-26 (supersedes the "unfinished jobs" list above)
All data collection is COMPLETE: ADS-Scale 9 models x 600 scenes; gap extension 6 models; real-image transfer 5 models x 3 datasets; fixed-pixel study 4 models x 3 datasets; Mini-o3 208/208; 23 published methods (Active-o3 N/A, Ground-R1 blocked, BCEA no code). No tmux jobs should be running; `scripts/resume_all.sh` is only needed if a job is lost.
Paper: `paper/main.pdf` = 10 pages total (body ends on page 8, references follow); `paper/supplement.pdf` = 14 pages. 0 undefined refs and 0 `??` macros at last build. Remaining recommended human steps: (1) read every sentence of paper/sec/*.tex once against results/aggregated/*.json (numbers are macros, but qualitative claims are prose); (2) spot-check COCO-SmallColor colour labels by hand (43% are "black"); (3) confirm CVPR template/anonymity requirements; (4) the geometry/"law" section is deliberately modest (size explains most of the predictable harm; distance adds a little; no quantitative transfer to real images); (5) text-coordinate remedy helps 5/9 models, hurts 2 (InternVL3), no effect on 2.
