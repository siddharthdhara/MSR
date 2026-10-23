# GO / REDESIGN / NO-GO — Pilot Decision (F0–F3)

**Current decision: REDESIGN, leaning toward GO with narrowed scope** (updated after 6 real-model
follow-ups: n=80 batch, cross-model replication, and an enumerate+recompute baseline; see F3 below).

**Primary finding, now cross-model and baseline-stress-tested:** low-contrast decoys produce a stale
(pre-edit) answer to a relational question **90% of the time on Qwen2.5-VL-3B [CI 76.9-96.0%] and 100%
of the time on LLaVA-OneVision-0.5B [CI 91.2-100%]** across 4 layouts x 4 predicates x 2 sizes x 2
margins — including at 8px, a size the plain counting baseline handles reliably. High-contrast decoys
of the same size produce the failure less often but non-trivially (15% on Qwen, **52.5% on LLaVA-OV**
[CI 37.5-67.1%]) — i.e. the effect is real and *stronger*, not weaker, on the smaller/weaker model.
Neither a cheap ambiguity/carefulness prompt, NOR an enumerate-then-symbolically-recompute VLM-only
baseline (12.5% correct [CI 6.9-21.5%]), NOR a REAL open-vocabulary detector (Florence-2-large-ft,
0/80 correct [CI 0.0-4.6%], never once detecting the decoy across the full sweep) fixes this. Still one
toy scene family, one seed, 2 of the required >=3 model families. SAM3 access has been requested by the
user through HF's proper gated-access flow and is pending approval — that remains the one comparison
that could still meaningfully change this picture (Florence-2's natural-photo training distribution is
a poor match for this synthetic scene domain, so its failure is suggestive but not definitive — see
Follow-up 7's caveat).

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

### Follow-up 5: cross-model replication on a second VLM family (LLaVA-OneVision-0.5B)
`ads/models/llava_ov_runner.py`, `scripts/batch_ambiguity_sweep_crossmodel.py`,
`results/raw/batch_ambiguity_sweep_llava_ov.jsonl`. Identical 80-case construction (same scenes,
predicates, sizes, margins, colors) replayed against `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`
(Apache-2.0, ungated, SigLIP vision encoder + Qwen2 LM with AnyRes tiling — architecturally distinct
from Qwen2.5-VL's native-resolution ViT). Run via a second detached `tmux` session; completed in full.

**Result: the qualitative pattern replicates across architectures, and the effect is stronger on this
model, not weaker:**

| | Qwen2.5-VL-3B | LLaVA-OneVision-0.5B |
|---|---|---|
| Low-contrast stale rate | 90.0% [76.9,96.0%] | **100.0% [91.2,100%]** |
| High-contrast stale rate | 15.0% [7.1,29.1%] | **52.5% [37.5,67.1%]** |
| Overall stale rate | 52.5% [41.7,63.1%] | 76.2% [65.9,84.2%] |

This is real cross-model evidence (TASK_LIST sec.7's "at least 3 different open VLM families"
requirement — 2 of 3+ now tested, a 3rd remains NOT STARTED) that the CHANGED_UNIQUE staleness failure
is not an artifact of one checkpoint. The direction (low-contrast >> high-contrast) holds in both models;
the magnitude is worse on the smaller/weaker LLaVA-OV-0.5B, consistent with (but not proof of) a
capability-scaling story that would need a 3rd, larger model family to confirm.

### Follow-up 6: enumerate+recompute baseline (approximates "detect everything, then recompute")
`scripts/enumerate_recompute_baseline.py`, `results/raw/enumerate_recompute_baseline.jsonl`. TASK_LIST
sec.6.1/F2 calls for a SAM3-all-instance-enumeration baseline before claiming a method gap exists; SAM3
(`facebook/sam3`) is gated on Hugging Face and the user did not authorize accepting those gated terms
this session (see HANDOFF.md). As an honest substitute — explicitly NOT a claim of SAM3-equivalent
detection quality — the same Qwen2.5-VL-3B model was asked to **enumerate** every object with its
approximate position (not answer the relational question directly), and the relational answer was then
**symbolically recomputed by string parsing** from that enumeration (pure Python, no further model call).
This tests whether "detect everything, then compute the answer deterministically" already solves the
problem using only the model's own enumeration ability.

**Result, on the identical 80 cases, with Wilson 95% CIs:**

| outcome | rate |
|---|---|
| Correct (recomputed "yellow") | 12.5% [6.9,21.5%] |
| Wrong/stale (recomputed "red"/other pre-edit color) | 42.5% [32.3,53.4%] |
| Honest abstain (ambiguous/no unique candidate in parse) | 45.0% [34.6,55.9%] |

Broken down by contrast: low-contrast cases are caught correctly **0% of the time** (72.5% wrong,
27.5% abstain) — the model's enumeration itself mostly fails to notice/correctly place the
low-contrast decoy, so there is nothing for the symbolic recompute to work with. High-contrast cases
fare better (25% correct, 62.5% abstain, 12.5% wrong) but still far from solving the problem.

**This is evidence AGAINST the "a cheap detection+recompute baseline already fixes it" NO-GO
explanation**, at least for this VLM-enumeration approximation of that baseline. It does NOT rule out a
real dedicated detector (SAM3, or any instance-segmentation model) performing better — that remains an
open, honestly-flagged gap (TASK_LIST's own registry still requires the real SAM3/ReLA comparison before
a full GO). But the single weakest-link assumption in the original REDESIGN rationale — "maybe just
asking the model to enumerate and recompute trivially fixes this" — was tested directly and did not
hold up.

### Follow-up 7: a REAL open-vocabulary detector baseline (Florence-2-large-ft), not a VLM approximation
`ads/models/florence2_detector.py`, `scripts/florence2_detect_recompute_baseline.py`,
`results/raw/florence2_detect_recompute_baseline.jsonl`. SAM3 (`facebook/sam3`) remains gated — the
user has now submitted the gated-access request through HF's own flow and asked to wait for approval
before using it (the correct, verifiable path; see HANDOFF.md). In the meantime, `microsoft/Florence-2`
(MIT license, open-vocabulary detection/grounding, a real trained vision model, NOT a VLM asked to
enumerate in free text) was used as an available real-detector baseline. Note: the original
`microsoft/Florence-2-large` checkpoint's custom remote code had multiple undocumented incompatibilities
with the installed `transformers` 5.16.1 (missing `forced_bos_token_id`/`_supports_sdpa` attributes, and
beyond that, MISSING embed_tokens/lm_head weights at load — a deeper problem, not just an attribute
rename); rather than keep patching third-party remote code blind, switched to
`florence-community/Florence-2-large-ft`, which is natively integrated into `transformers` 5.16.1 itself
(`Florence2ForConditionalGeneration`, no `trust_remote_code`, no patching, clean weight load).

**Sanity check (not part of the 80-case scoring):** on the clean, no-decoy base scene, Florence-2
correctly detects **3 of 3** ground-truth objects via `<CAPTION_TO_PHRASE_GROUNDING>` with a generic
"colored shapes" prompt. This establishes it as a working detector on this scene domain before using it
as a baseline.

**Result on the identical 80 CHANGED_UNIQUE cases: 0/80 correct [Wilson 95% CI 0.0-4.6%].** Florence-2
detected **exactly 3 boxes — always the 3 original objects, never the decoy — in all 80 cases**,
including every 8px/high-contrast case (the condition where the Qwen direct-prompt baseline's counting
succeeded reliably). This is a cleaner, stronger-evidence version of Follow-up 6's finding: a REAL
open-vocabulary detector, not a VLM-enumeration proxy, also fails to find the decoy across the entire
sweep, and — notably — performs WORSE than the VLM-enumeration approximation (0% vs 12.5% correct).

**Important caveat, stated plainly:** this is likely in part a domain-mismatch artifact, not necessarily
evidence that detectors in general cannot find small/low-contrast decoys. Florence-2 is trained on
natural photographs; this toy scene domain (flat-color primitive shapes on a flat background) is far
from its training distribution, and `<CAPTION_TO_PHRASE_GROUNDING>` with a generic caption may cap out
at a small fixed number of "most salient" regions regardless of decoy visibility, rather than genuinely
failing to perceive the decoy the way a VLM might. This result should NOT be read as "no detector could
find this decoy" — only as "this specific available, real, ungated detector did not, on this specific
task formulation." The SAM3 comparison (pending user's gated-access approval) is the one that would
actually settle whether a stronger/more relevant detector changes this picture, and remains the
load-bearing open question.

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
- Why not GO outright, even now: Follow-ups 4-7 closed four gaps from earlier versions of this document
  (sample size, cross-model evidence, a VLM-based non-prompting baseline, AND a real non-VLM detector
  baseline) and the finding survived all four — a materially stronger position than the session started
  with. What remains open: (a) only 2 of the TASK_LIST sec.7-mandated >=3 model families tested, both
  relatively small (3B, 0.5B); (b) the real detector tested (Florence-2) is domain-mismatched (natural-
  photo training vs. this toy synthetic scene distribution), so its 0/80 result, while real, is
  suggestive rather than definitive — SAM3 (pending the user's gated-access approval) is specifically
  trained for broader concept-level segmentation and might behave differently; (c) still one toy
  synthetic scene family (axis-aligned primitives on a flat background), one frozen relational-question
  template style, and a coarse grid rather than a true adversarial/gradient optimizer per TASK_LIST
  sec.5.
- The next session must (a) test a 3rd, ideally larger/stronger model family, (b) re-run the detector
  baseline with SAM3 once gated access is approved (request submitted, pending), and (c) move beyond the
  toy primitive-shape scene generator toward something closer to CLEVR-Ref+ or real images, partly to
  also give Florence-2/SAM3 a more in-domain test, before any claim extends past this synthetic setting.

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
