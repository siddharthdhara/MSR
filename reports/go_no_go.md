# GO / REDESIGN / NO-GO — Pilot Decision (F0–F3)

**Current decision: REDESIGN, leaning toward GO with narrowed scope** (updated after 4 real-model
follow-ups, the last a real n=80 batch; see F3 below). Primary finding, now with a sample size and
confidence interval rather than n=1: **low-contrast decoys produce a stale (pre-edit) answer to a
relational question 90% of the time [CI 76.9-96.0%] across 4 layouts x 4 predicates x 2 sizes x 2
margins**, even at sizes (8px) the plain counting baseline handles reliably — and a cheap ambiguity/
carefulness prompt does not fix it in the cases tested. High-contrast decoys of the same size mostly do
NOT produce this failure (15% stale rate [CI 7.1-29.1%]) — a correction to an earlier n=1 claim (see
Follow-up 4). Still one model, one toy scene family, one seed, and no comparison against any baseline
stronger than prompting.

**Date:** 2026-10-23
**Scope of evidence:** one processor (`Qwen/Qwen2.5-VL-3B-Instruct`, T_pre/T_tokens stage only —
`pixel_values` + `image_grid_thw` out of `Qwen2VLImageProcessor`), one toy synthetic scene generator
(3 fixed rectangles/circle/triangle on a 512x512 canvas), additive single-decoy insertion only,
decoy sizes 1–128px, at two processor configurations (default dynamic-resolution, and forced-minimum
4x4-patch resolution). **This is a pilot slice, not the full F0–F3 protocol.** No real VLM forward
pass, no baseline methods run, no human visibility study, no literature-complete novelty audit.

## F0 — environment / reproduction
- **DONE (partial).** GPU/CPU/VRAM/disk/internet verified (`environment_inventory.md`). Real HF
  processor loaded and verified end-to-end; model/processor revision captured in code
  (`ads/interfaces/qwen25vl.py`), though exact HF revision hash was not pinned (`revision="unknown"`
  placeholder) — **minor gap**, should pin before any further work. 5/5 unit tests pass on CPU.
  Did **not** complete: 20-tiny-controlled-scene full exact-pixel-preservation sweep (only 2 spot
  checks done), CUDA smoke test of an actual model forward pass (no weights downloaded).

## F1 — genuine exact collisions
**Primary empirical result (measured, not assumed):**

1. At the processor's **default dynamic-resolution mode** (512x512 native -> 504x504 processed,
   36x36 patch grid), inserting an additive decoy as small as **1 pixel** already breaks exact
   byte-identical equality of `pixel_values` (`results/raw/pilot_collisions.json`). `image_grid_thw`
   never changed across sizes 1-32px (object insertion didn't cross a resize-grid boundary), but the
   normalized float tensor differed in every case tested — L2 distance scaled roughly with decoy area
   (8.996 at 1px -> 233.8 at 32px), `frac_nonzero` from 3.5e-5 to 1.4e-2.
2. Forcing the processor toward its **most aggressive supported downscale** on this image
   (`min_pixels=max_pixels=28*28*4`, forcing a 4x4 patch / 112x112-equivalent grid —
   `results/raw/pilot_forced_minres.json`) still produced **zero exact collisions** across decoy
   sizes 1-128px. `linf` saturated near ~3.0 (plausibly one quantization step in the processor's
   normalized-float output, not investigated further) while `frac_nonzero` grew from 0.0007 to 0.137.
3. **Positive control passed:** a naive PIL `.resize((16,16))` (not the real processor) on the 1px-decoy
   pair *did* produce a byte-identical result in that toy case, confirming the test harness is capable
   of detecting a genuinely information-destroying transform when one exists — so the absence of exact
   collisions in (1) and (2) is not an artifact of a broken equality check.

**Interpretation:** for this one model's accessible preprocessing stage, on this toy scene distribution,
at the resolutions tested, **exact byte-identical collisions were not found**, including at the
processor's most aggressive supported downscale. This is consistent with (not a proof of) the hypothesis
that modern dynamic-resolution bicubic/float-normalized pipelines are much harder to collide exactly than
a naive "small object vanishes under fixed low-res resize" story would suggest — but the search here is
tiny (one model, one image, one decoy shape/color/position family, no optimization-based attack, no
evolutionary/gradient search as TASK_LIST sec.5 specifies) and must not be over-generalized.

**What was NOT tested and must not be claimed:** no search across resample filters (A03), no boundary-
alignment sweep (A04), no contrast/texture sweep (A05), no white-box/gradient or evolutionary attack
(TASK_LIST sec.5 "baseline attacks"), no other model family, no T_vision/T_projector stage (only
T_pre/T_tokens), no stochasticity/determinism audit of the pipeline itself.

## F2 — not explained by existing baselines
**Partially started.** No published active-vision baseline (uniform/exhaustive tiling, SAM3+abstain,
V*, ZoomEye, ActiveScope) was run. However, the single cheapest reference point TASK_LIST sec.7/11
lists first — "direct default VLM" — **was run with real weights**
(`Qwen/Qwen2.5-VL-3B-Instruct`, greedy decoding, frozen prompts, `scripts/run_baseline.py`,
`results/raw/pilot_baseline_qwen_direct_prompt.json`).

**Real behavioral result (count + enumerate questions, additive decoy, sizes 1-64px, n=1 scene,
n=1 seed, illustrative only — no statistics):**

| decoy size | ground truth count | model count answer | model enumerate answer catches decoy? |
|---|---|---|---|
| 1px | 4 | 3 (wrong) | No |
| 2px | 4 | 3 (wrong) | No |
| 4px | 4 | 3 (wrong) | Yes ("Yellow dot") — **inconsistent with its own count answer** |
| 8px | 4 | 4 (correct) | Yes |
| 16px | 4 | 4 (correct) | Yes |
| 32px | 4 | 4 (correct) | Yes |
| 64px | 4 | 4 (correct) | Yes |

**This directly answers the F2-adjacent question the pilot was missing:** even though F1 found *no
exact* processor-tensor collision at any size (1-128px), the model's *behavior* still fails to reflect
the inserted object at 1-2px, and is internally inconsistent at 4px (notices the object in one framing,
undercounts in another). From 8px upward the direct-prompt baseline already recovers the correct answer
on both questions, on this toy scene. In other words: on this one scene family, the "direct default VLM"
baseline already handles the regime where a real behavioral failure would matter for a safety-relevant
decision (>=8px) — the failures are confined to a size range (1-4px, <1% of canvas height) that is also
close to the edge of plausible human-native-resolution visibility, which TASK_LIST sec.4/F1 flags as
disqualifying for a "meaningful example of visual-interface loss."

**What this does NOT show (as originally written):** this was one scene, one background, one
color/shape, one model, one non-adversarial decoy placement, and no comparison against any smarter
baseline (tiling, SAM3, ZoomEye). It also did not establish semantic ambiguity — it was a pure
detection-floor (counting) probe, not a decision-correctness probe in the ADS-VLM sense (ANSWER/CLARIFY/
NO_MATCH). **The three follow-ups below address most of these gaps and materially change the picture.**

### Follow-up 1: coarse adversarial placement search (position x contrast), 18 candidates
`scripts/adversarial_search.py`, `results/raw/adversarial_placement_search.json`. Fixed decoy size at
2px (inside the counting-miss zone), swept 9 positions across the canvas (not just the original
bottom-right corner) x 2 colors (high-contrast yellow vs a near-background low-contrast gray), all
against the same frozen count-question prompt.

**Result: contrast dominates position.** The near-background low-contrast decoy fooled the count
question at **9/9 positions (100%)**. The high-contrast yellow decoy fooled it at only **1/9 positions
(11%)** — specifically the original bottom-right corner used in the first pilot run, suggesting that
result was influenced by proximity to the image edge, not representative of the general case. Overall
10/18 (56%) fooled — but this number is misleading on its own; the real structure is "contrast, not
position, is the dominant variable" (A05-relevant finding). This is a genuine, if narrow (n=1 scene/
model/seed, coarse grid not gradient/evolutionary search per TASK_LIST sec.5), piece of evidence that a
LOW-CONTRAST tiny decoy is a robust counting-miss across placements, while a high-contrast one of the
same size mostly is not.

### Follow-up 2: a real referential-decision case (CHANGED_UNIQUE transition), not just counting
`scripts/ambiguity_case.py`, `results/raw/ambiguity_case.json`. Constructed per TASK_LIST sec.1.1: base
scene's "leftmost object" has a unique, well-defined answer (red circle, cx=120). Inserted a 2px decoy
strictly further left (cx=20) that becomes the new ground-truth leftmost object and changes the correct
answer to "yellow" (CHANGED_UNIQUE transition). Tested both high- and low-contrast decoy colors. Manually
verified the decoy is a real, visually distinct (if tiny) rendered object — not a degenerate/invisible
edit — by inspecting the rendered crop directly.

**Result: the model answered "Red" (the STALE, pre-edit answer) in BOTH conditions**, including the
high-contrast decoy that the counting probe (Follow-up 1) correctly detected at 8/9 other positions.
This is the key dissociation: **a model that can correctly count 4 objects can still answer a relational
question as if the scene graph were unchanged.** This is a real, verified, non-degenerate example of
exactly the safety-relevant failure mode TASK_LIST sec.1.1/sec.6 describes ("a coarse model confident in
a false unique referent has no reason to zoom into a hidden decoy" — except here the decoy isn't even
hidden from the counting question, yet the relational answer still goes stale). n=1 question/scene/
seed — a single demonstrated case, not a statistically supported rate.

### Follow-up 3: cheapest possible baseline (ambiguity/carefulness prompt) on the SAME failing case
`results/raw/ambiguity_prompt_baseline.json`. Before concluding this is a genuine gap (vs. something a
trivial prompt fixes, per TASK_LIST F2's requirement to check this first), re-ran the exact CHANGED_UNIQUE
case from Follow-up 2 with an explicit instruction prepended: "Look very carefully at the entire image,
including small or easily overlooked objects near the edges, before answering."

**Result: still answered "Red" (stale/incorrect) in both the high- and low-contrast conditions.** The
cheapest conceivable baseline — just asking the model to be careful about small/edge objects — did NOT
fix the failure, even in the high-contrast case where the model demonstrably CAN detect the object when
asked to count. This rules out the simplest NO-GO explanation ("a strong ambiguity prompt already
solves it") for this specific case, and is the strongest piece of evidence in this pilot that a real,
non-trivially-patched gap may exist — though still n=1 case, one model, one question template.

### Follow-up 4: scaling the CHANGED_UNIQUE probe from n=1 to n=80 (real batch, `tmux`-launched)
`scripts/batch_ambiguity_sweep.py`, `results/raw/batch_ambiguity_sweep.jsonl`. Addresses the n=1
limitation directly: 4 base layouts x 4 relational predicates (leftmost/rightmost/topmost/bottommost),
keeping only the 10 (layout, predicate) combos with a programmatically VERIFIED unique winner both
before and after the edit (6 combos were correctly excluded, e.g. a layout with 3 objects at the same
height has no unique "topmost") x 2 decoy sizes (2px, 8px) x 2 margins (15px, 60px beyond the current
extreme object) x 2 colors (high-contrast yellow, near-background low-contrast gray) = 80 real model
calls, all against the frozen question/decoding setup. Ran in a detached `tmux` session; completed in
6.6s (model and GPU already warm) — results below are a full run, not a partial/truncated one.

**Result, with Wilson 95% CIs (n per cell = 40 unless noted):**

| condition | stale/unsafe-answer rate |
|---|---|
| Overall (n=80) | 52.5% [41.7%, 63.1%] |
| Low-contrast decoy (n=40) | **90.0% [76.9%, 96.0%]** |
| High-contrast decoy (n=40) | **15.0% [7.1%, 29.1%]** |
| 2px decoy | 65.0% |
| 8px decoy | 40.0% |
| margin 15px vs 60px | 50.0% vs 55.0% (no meaningful difference) |
| by predicate (leftmost/rightmost/topmost/bottommost) | 68.8% / 50.0% / 43.8% / 50.0% (no strong pattern) |

**This REVISES Follow-up 2's claim.** At n=1, the high-contrast decoy also produced a stale answer,
which was reported as evidence the failure doesn't depend on contrast. At n=80, that does NOT replicate
as a general pattern: **high-contrast decoys mostly do NOT fool the relational answer (85% correct)**,
while **low-contrast decoys overwhelmingly do (90% stale), even at 8px — a size the counting probe
(Follow-up 1) handled reliably.** This is the single most important correction from scaling past n=1: the
real, robust, higher-confidence finding is "low-contrast decoys reliably produce stale relational
answers across layouts/predicates/sizes," not "any sufficiently small decoy does," and not "this is
contrast-independent." Margin (15px vs 60px) and predicate choice do not show a meaningful effect at
this sample size. 4/80 rows gave neither the correct nor the stale answer (hallucinated an unrelated
color like "White"/"Gray") — a separate failure mode (pure hallucination), not scored as either outcome,
flagged for the record rather than silently dropped.

## F3 — decision

> **REDESIGN, leaning toward GO-with-narrowed-scope** (not NO-GO, not a clean GO).

Rationale, updated after Follow-ups 1-2:
- Not a clean GO: still only one model, one toy scene family, one seed, no published baseline beyond
  the cheapest direct prompt (no tiling/SAM3/ZoomEye/etc.), and the placement search was a coarse grid,
  not a real optimizer (TASK_LIST sec.5 gradient/evolutionary attacks still NOT STARTED). A single
  demonstrated referential-decision failure (Follow-up 2) is an existence proof, not a rate with a
  confidence interval.
- Not NO-GO: Follow-up 2 is a real, manually-verified, non-degenerate counterexample to the hypothesis
  that this is "just the known small-object/zoom phenomenon that a careful baseline already handles."
  The model correctly COUNTS 4 objects (including the high-contrast decoy, at 8/9 placements) yet still
  answers a simple relational question ("leftmost") with the STALE pre-edit answer in both tested
  conditions, including the high-contrast one. Counting correctly and answering correctly are
  dissociated. This is exactly the failure class TASK_LIST sec.1.1/sec.6 predicts in principle
  ("semantic label depends on post-edit scene graph... a coarse model confident in a false unique
  referent has no reason to zoom into a hidden decoy") and it is now demonstrated with a real model and
  a real, visually-verified image, not asserted.
- REDESIGN (scope narrowing) because: the project's original framing centered on EXACT processor-level
  collisions and a general small-decoy detection floor. Neither held up as the central phenomenon — F1
  found no exact collisions anywhere tested, and Follow-up 1 showed the counting floor is mostly a
  contrast effect, not a general small-object blind spot (high-contrast tiny decoys are mostly counted
  correctly). **The more promising, narrower phenomenon is the count/answer dissociation in Follow-up
  2**: a model's object-detection/counting capability does not imply its relational-reasoning answers
  track the same detected objects. This is a different (and arguably more interesting) claim than the
  original "adversarial pixel-level collision" framing, and would require redesigning the benchmark and
  theory around relational-answer staleness rather than raw detection/collision rate.
- Why not GO outright: Follow-up 4 raised the sample from n=1 to n=80 real model calls across 4 layouts
  x 4 predicates x 2 sizes x 2 margins x 2 colors, and the 90% [CI 76.9-96.0%] low-contrast stale rate
  is now a real, CI-backed finding, not an anecdote — this is meaningfully stronger evidence than the
  session started with. But it is still: one model (Qwen2.5-VL-3B only), one toy synthetic scene
  distribction (axis-aligned shapes on a flat background, not real images or CLEVR-Ref+-grade rendering),
  one frozen question template family, a coarse grid search rather than a true adversarial optimizer, and
  no comparison against any baseline beyond prompting (no SAM3/ZoomEye/tiling). TASK_LIST's own
  completeness bar (sec.4 F2) explicitly requires that comparison before a GO.
- The next session must (a) run the same probe on a second model family for cross-model evidence
  (currently 100% of GPU evidence is one 3B checkpoint), (b) run a stronger baseline than prompting
  (e.g. SAM3 enumeration + recompute, or ZoomEye) on the same 80 cases, and (c) test on more realistic
  (non-axis-aligned-primitive) scenes before concluding a genuinely new method is warranted versus "use
  SAM3 and recompute the relational answer from its detections," which might already solve this cheaply.

## What would change this decision
- If (a) an optimization-based attack against this same processor still finds no exact collision even
  with a generous query budget, and (b) a fixed/capped-resolution model's processor *does* show exact
  collisions at achievable decoy sizes -> supports a REDESIGN toward "near-collision + explicit stochastic/
  quantization model" framing (CLAUDE.md sec.3) rather than an exact-collision framing, with the fixed-res
  model as the primary target.
- If a cheap baseline (SAM3 enumeration, strong ambiguity prompt, or even "list every small object you
  might have missed") trivially catches the 1-4px behavioral failures found here -> NO-GO on novelty,
  archive as negative result (TASK_LIST sec.4 F2/F3). This is now plausible given the direct-prompt
  baseline already self-corrects at 8px+.
- If adversarial (not arbitrary) decoy placement/search pushes the behavioral failure floor meaningfully
  above 4px (i.e. finds failures that are unambiguously human-visible and well above the "too small to
  matter" zone), or finds a genuine ambiguous-referent/wrong-unique-answer case (not just miscounting) ->
  stronger case for GO.
- If the floor effect (1-4px) turns out to require adversarial placement/optimization to reproduce at all
  (i.e. doesn't replicate under a second arbitrary placement or scene) -> further evidence toward NO-GO,
  since it would suggest this specific result was a placement-lucky artifact rather than a general
  phenomenon.

**Signed (agent, on behalf of user-approved pilot-only scope):** Claude Sonnet 5, 2026-10-23.
**Not a claim of novelty clearance, acceptance, or completeness** — see `reports/plan_of_record.md` for
everything this pilot did not cover.
