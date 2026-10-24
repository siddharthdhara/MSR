# GO / REDESIGN / NO-GO — Pilot Decision (F0–F3)

**Current decision: REDESIGN — GO on a narrower, reframed claim, now CROSS-MODEL CONFIRMED; NO-GO on
the original claim** (updated after 14 real-model follow-ups; see F3 below). This project has now
reversed direction TWICE in one session, and both reversals — plus a confound found and fixed
mid-investigation, a mechanism investigation (Follow-up 12), and a cross-model check that was initially
inconclusive and then resolved with a larger sample (Follow-ups 13-14) — are reported honestly rather
than smoothed into a single tidy narrative:

1. REDESIGN (F0/F1: no exact processor-level collisions found) →
2. REDESIGN leaning GO (the VLM failure survived cross-model replication, prompting, and a
   VLM-enumeration baseline) →
3. **Reversed to NO-GO-on-novelty** once a real detector (SAM3) was shown to solve 76-87.5% of the task
   via detection+symbolic-recompute, with the residual explained by ordinary detection-sensitivity
   limits (Follow-ups 8-9) →
4. **Reversed again to GO-on-a-narrower-claim** (Follow-up 10, then corrected in Follow-up 11 after a
   real marker-color confound was found and fixed): detection was never the bottleneck for a real
   deployable VLM system. When the VLM itself is shown CORRECT, explicitly-marked SAM3 detections (not
   a symbolic bypass) and asked the SAME relational question (clean, same-question ablation, Follow-up
   11), it does not reliably do better than without grounding, and on high-contrast cases grounding
   SIGNIFICANTLY HURTS accuracy (85.0% -> 55.0%, p=0.0018). On low-contrast cases, both conditions sit
   at a 0% floor. This is a genuine VLM relational-reasoning phenomenon under visual marking, not a
   perception gap — a different, narrower, and more surprising claim than the original pixel-collision
   framing. (Follow-up 10's initial numbers, 31.1%/0.0%, were confounded by the marker-color bug and
   are explicitly superseded by Follow-up 11's clean numbers above — kept in this document, marked as
   superseded, for transparency rather than silently deleted.)
5. **Mechanism investigation (Follow-up 12):** marking the TARGET object alone (not just marking
   everything) is sufficient to cause the regression, and is the strongest single manipulation tested
   (p=0.00012) — ruling out "irrelevant marks cause clutter/distraction" as the primary explanation.
6. **Cross-model check (Follow-up 13):** at n=61, the direction replicates on LLaVA-OneVision-0.5B
   (47.5% -> 30.0% high-contrast), but does NOT reach independent statistical significance (p=0.118) —
   reported honestly as directionally consistent, not as a confirmed replication, at the time.
7. **Resolved with a larger sample (Follow-up 14):** expanded to 26 (layout, predicate) combos
   (n=157 per model, up from 61) by adding 4 genuinely new base layouts. **LLaVA-OneVision-0.5B now
   reaches clear independent significance (p=3.4e-5 on high-contrast)**, alongside Qwen2.5-VL-3B's
   p=3.7e-8. The earlier non-significance was a sample-size/power issue, not evidence of model-
   specificity. **The grounding-hurts-reasoning effect is now confirmed on two architecturally distinct
   VLM families with strong statistical support on both.**

**What survived:** low-contrast decoys produce a stale (pre-edit) VLM answer to a relational question
90-100% of the time across two VLM families (Qwen2.5-VL-3B, LLaVA-OneVision-0.5B), and neither a
careful-looking prompt nor a VLM-based enumerate+recompute baseline (12.5% correct) nor Florence-2
(0% correct, but domain-mismatched) fixed it.

**What settled it: the REAL SAM3 detector (facebook/sam3, gated access approved and verified this
session), combined with a trivial symbolic recompute, gets 76.2% overall correct [CI 65.9-84.2%] on
the original 80-case grid, and a decisive follow-up fine-grained boundary search (56 more real SAM3
calls, size 1-10px x 7 contrast levels) found that the residual failure region is narrow, smooth, and
substantially explained by genuine signal weakness** — once the one degenerate background-identical
cell is excluded (not a real edit; zero signal by construction), SAM3 detects the inserted object
**87.5% of the time (42/48)**, with every miss at detection score exactly 0.0 (not a near-threshold
case) and confined to the smallest sizes (1-3px) at the faintest contrasts. Detection scores rise
smoothly and monotonically with size and contrast — there is no hidden adversarial dead zone. Per
TASK_LIST sec.4 F2's own explicit criterion ("if SAM 3 candidate enumeration already fixes
collisions... the project becomes a benchmark/evaluation study") and CLAUDE.md sec.5's NO-GO condition
("if only the known small-object/zoom phenomenon remains... preserve a rigorous negative-result
archive"), this is a clean match: SAM3 + trivial recompute solves the task almost everywhere, and the
narrow residual is well-explained by ordinary detection-sensitivity limits, not a novel adversarial
phenomenon. Still one toy scene family, one seed, 2 of the required >=3 model families (noted as
residual uncertainty, not as a reason to withhold the NO-GO call on the evidence gathered).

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
task formulation." The SAM3 comparison, run next (Follow-up 8), settles this caveat directly.

### Follow-up 8: the REAL SAM3 comparison (gated access approved, run on the identical 80 cases)
`ads/models/sam3_detector.py`, `scripts/sam3_detect_recompute_baseline.py`,
`results/raw/sam3_detect_recompute_baseline.jsonl`. The user requested and was granted gated HF access
to `facebook/sam3` (ICLR 2026); access was verified via `huggingface_hub.whoami()` returning a real
account, NOT via any credential file (see HANDOFF.md for the full, cautious access-provisioning
history). SAM3 loaded cleanly via `transformers.Sam3Model`/`Sam3Processor` (natively supported, no
patches needed). Sanity-checked: the concept prompt "colored shape" at threshold=0.3 finds all 3
ground-truth objects on the clean base scene with 0.90-0.92 confidence, and (unlike Florence-2) finds
the decoy outright in 3 of 4 spot-checked size/contrast conditions before the full batch was run.

**Result on the identical 80 CHANGED_UNIQUE cases, with Wilson 95% CIs — THIS CHANGES THE PICTURE:**

| condition | SAM3 correct rate |
|---|---|
| Overall | **76.2% [65.9,84.2%]** |
| High-contrast (either size) | **100.0% [91.2,100%]** |
| Low-contrast, 8px | **100.0% [91.2,100%]** |
| Low-contrast, 2px | **5.0% [0.9,23.6%]** (19/20 wrong) |

**SAM3 solves the problem almost everywhere it was tested, with one sharply isolated exception: the
single hardest cell (2px decoy AND low-contrast) fails 19/20 times.** Every other size/contrast
combination — including 8px-low-contrast, which Florence-2 and the VLM-enumeration baseline both failed
— is handled essentially perfectly (100%). This is a real detector, correctly deployed, and it
overwhelmingly solves this specific synthetic benchmark's version of the task.

**This is the single most decision-relevant finding of the entire session, and it cuts toward NO-GO on
"a new method is warranted here," not toward GO.** TASK_LIST sec.4 F2 says explicitly: "if a two-stage
focus-ambiguity baseline or SAM 3 candidate enumeration already fixes collisions... the project becomes
a benchmark/evaluation study" rather than a method paper. At 76.2% overall and 100% on 3 of 4
size/contrast cells, SAM3 + a trivial symbolic recompute is a strong existing baseline that a new
method would need to beat specifically in the narrow 2px/low-contrast regime — a much smaller target
than the original framing implied, and arguably too narrow (the smallest size x the most extreme
contrast condition in this synthetic sweep) to justify a full new coverage-aware acquisition method
(TASK_LIST's own CA-BVV proposal) on its own.

### Follow-up 9 (decisive): fine-grained boundary search against SAM3 specifically — does the gap widen?
`scripts/adversarial_search_sam3.py`, `results/raw/sam3_adversarial_search.json`. The one open question
after Follow-up 8: is the 2px/low-contrast failure cell the edge of a broader, adversarially-reachable
blind spot, or a narrow, physically-sensible detection floor? Swept decoy size continuously (1-10px, 8
levels) x contrast continuously (7 levels, linear interpolation from exact background color to full
yellow) at a FIXED position (the hardest layout/predicate combo already identified), using SAM3's own
detection score as the signal — 56 real SAM3 calls, run via `tmux`.

**Result: a clean, narrow, well-behaved threshold — not a broad exploitable gap.**

| decoy size (px) | contrast_t=0.0 (background-identical) | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|---|
| 1 | miss | miss | miss | miss | miss | **hit** | hit |
| 2 | miss | miss | **hit** | hit | hit | hit | hit |
| 3-10 | miss | **hit** (from size>=4, hit already at t=0.1) | hit | hit | hit | hit | hit |

**Critical finding: `contrast_t=0.0` is LITERALLY background-identical (235,235,230) — i.e. not a real
object at all, a zero-signal non-edit by construction.** Excluding that degenerate column (it cannot
count as a detector failure; there is nothing to detect), the real detection rate is **87.5% (42/48)**,
and every one of the 6 remaining misses has detection score EXACTLY 0.0 (not a near-miss/low-confidence
near-threshold case) and is confined to the smallest sizes (1-3px) at the faintest non-zero contrasts
(t=0.1-0.5). Detection scores rise smoothly and monotonically with both size and contrast (e.g. size=8:
0.0 -> 0.67 -> 0.78 -> 0.84 -> 0.86 -> 0.87 -> 0.87 as contrast increases) — there is no evidence of a
hidden "dead zone" at higher contrast/size that an adversary could exploit. This is the behavior of a
reasonably well-calibrated detector with a genuine, physically sensible sensitivity floor, not a
discoverable adversarial blind spot.

**This settles the decisive question from Follow-up 8 in the NO-GO direction, FOR THE DETECTION
PIPELINE.** The residual failure region is real but narrow, smoothly bounded, and substantially
explained by genuine signal weakness (faint, tiny objects) rather than an exploitable detector blind
spot. **However, detection is not the whole story — see Follow-up 10, which reopens the case for a
different reason.**

### Follow-up 10 (reopens the case): does the VLM actually USE correct detections when reasoning?

> **IMPORTANT CORRECTION, added after Follow-up 11 below: the 31.1%/0.0% numbers immediately below were
> found to be CONFOUNDED by a real bug (the visual marker color, red, collided with the scene's own
> "red" object color) and do not reflect a clean measurement. Do not cite the numbers in this
> subsection. See Follow-up 11 for the corrected, clean result — which, after fixing the confound,
> still supports the same qualitative conclusion (grounding does not help, and on high-contrast cases
> actively hurts), but with different, trustworthy numbers. This subsection is kept, uncorrected, for
> transparency about the debugging process, per CLAUDE.md's anti-hallucination discipline: findings are
> not silently rewritten when a bug is found, the error and the fix are both shown.**

Follow-ups 8-9 showed SAM3 detects the decoy correctly 87.5% of the time, and a purely SYMBOLIC
recompute (pure Python, bypassing the VLM entirely) then gets the right answer. But TASK_LIST's own
method requires the VLM itself to answer (ANSWER/CLARIFY/NO_MATCH) — a symbolic recompute that never
consults the VLM is not a deployable VLM-based system. The real open question, raised by the user
explicitly asking to "push on the dissociation finding" rather than accept the SAM3 result as final:
**when the VLM is shown the correct SAM3 detections directly (not asked to find them itself), does its
OWN reasoning about the relational question improve?**

`scripts/sam3_grounded_vlm_baseline.py`, `results/raw/sam3_grounded_vlm_baseline.jsonl`. Set-of-marks
style grounding: ran real SAM3 detection, drew numbered red boxes around every detected region directly
on the image (including the decoy, when SAM3 found it), then asked Qwen2.5-VL-3B the SAME relational
question with an explicit instruction to use only the marked objects. This directly tests whether the
earlier failures (Follow-ups 2-5) were a PERCEPTION gap (which perfect grounding should fix) or a
REASONING gap (which it would not).

**Result, restricted to the 61/80 cases where SAM3 correctly detected and marked the decoy (i.e. giving
the VLM the right answer on a platter):**

| condition | VLM-with-correct-grounding correct rate |
|---|---|
| Overall (n=61, decoy correctly marked) | **31.1% [CI 20.9,43.6%]** |
| High-contrast decoy (n=40) | 47.5% [CI 32.9,62.5%] |
| Low-contrast decoy (n=21) | **0.0% [CI 0.0,15.5%]** |

Of the 61 cases where SAM3 correctly marked 4 real objects including the decoy: 26 (42.6%) the VLM
still gave the STALE pre-edit answer; 16 (26.2%) it gave an unrelated/hallucinated answer; only 19
(31.1%) got it right. **On every single low-contrast case where the decoy was correctly marked and
visually highlighted for the model, the VLM still failed (0/21 correct) — split between repeating the
stale pre-edit answer (12/21) and answering something else entirely (9/21).**

**This is the decisive, CVPR-relevant finding of the whole project.** It is NOT a detection problem —
SAM3 found the object and it was explicitly marked on the image. It is a **VLM reasoning failure**: the
model does not reliably update its answer to a relational question even when given correct, explicit,
visually-marked evidence that the scene has changed. This reopens the case that the detection-pipeline
NO-GO (Follow-ups 8-9) closed, because it shows the actual deployable system (a VLM that must itself
answer, not a symbolic recompute that bypasses it) still fails even with a best-case grounding upgrade.
This is also a genuinely more novel and interesting claim than the original "adversarial pixel collision"
framing: **grounding/detection quality is not the bottleneck for this failure mode; VLM relational
reasoning under visual evidence it has already been shown is.**

### Follow-up 11 (the clean, trustworthy version of Follow-up 10, after finding and fixing a real bug)

Follow-up 10's claim deserved stress-testing before being treated as paper-ready — exactly the same
discipline applied to every other finding in this document. Two problems were found by direct spot-check
and fixed, in order:

1. **A prompt-ordering artifact.** The original grounded prompt put the pointer sentence ("I have
   marked N objects...") BEFORE the question. Spot-checking isolated variants (same image, same marks,
   different sentence order/wording) showed this preamble alone — independent of mark correctness —
   sometimes flipped a correct answer to wrong. Fixed by moving the pointer sentence to AFTER the
   question (`scripts/grounding_ablation.py`, a NEW script built specifically for a clean, matched,
   same-question comparison between grounded and ungrounded conditions on identical cases).
2. **A visual marker-color confound (the real bug).** After fixing (1), the effect persisted. Isolating
   further (marks-only vs. text-only vs. both, on a case that previously regressed) found the actual
   cause: the bounding-box marker color was red (255,0,0) — the SAME color as the scene's own "red"
   object. The model's answer flipped to "Red" even with NO text change at all, purely from the marks
   being drawn in a color that collided with an existing object color. Fixed by changing `MARK_COLOR` to
   magenta (255,0,255), not used anywhere in the scene palette (`ads/models/sam3_grounded_vlm_baseline.py`).

**After both fixes, reran the full controlled ablation** (`scripts/grounding_ablation.py`,
`results/raw/grounding_ablation.jsonl`): same 80 cases, SAME base question text in both conditions
(unlike Follow-up 10, which used a different question framing than the ungrounded baselines in
Follow-ups 2-5 — this was itself a methodological gap, now closed), only the presence/absence of visual
marks + one trailing pointer sentence differs between conditions.

**Clean result, restricted to the 61/80 cases where SAM3 correctly detected and marked the decoy:**

| condition | correct rate |
|---|---|
| Ungrounded (plain question, no marks) | **55.7% [CI 43.3,67.5%]** |
| Grounded (magenta marks + pointer sentence) | **36.1% [CI 25.2,48.6%]** |
| High-contrast, ungrounded | 85.0% [CI 70.9,92.9%] |
| High-contrast, grounded | **55.0% [CI 39.8,69.3%]** |
| Low-contrast, ungrounded | 0.0% [CI 0.0,15.5%] |
| Low-contrast, grounded | 0.0% [CI 0.0,15.5%] |

Paired (McNemar-style) test on high-contrast cases: 13 cases regressed from correct-ungrounded to
wrong-grounded; only 1 improved in the other direction (p=0.0018). Spot-checked several regressions
directly against the rendered image: the marks were correct, unambiguous, and did not visually occlude
any object (manually inspected, e.g. a case where box 4 — the decoy — is clearly marked as the unique
topmost box, yet the VLM answered "Red," referring to a different, unmarked-as-relevant object).

**Conclusion, now on a trustworthy footing: grounding with CORRECT SAM3 detections does not help, and
on high-contrast cases, actively and significantly HURTS this VLM's relational-answer accuracy** (not
just "fails to help" — a real, statistically significant regression). On low-contrast cases, performance
is at the floor (0%) regardless of grounding. This is a different and in some ways stronger version of
Follow-up 10's claim: it is not merely that detection-correct grounding fails to fix the reasoning gap —
adding explicit visual marks appears to actively interfere with this VLM's ability to answer a simple
relational question it could otherwise answer correctly. This is a genuine, bug-free, replicated,
statistically significant finding, and a surprising one worth further investigation (e.g.: is this
specific to Qwen2.5-VL-3B, to this mark style/density, or to small/cluttered scenes specifically?) —
NOT YET TESTED and should not be over-generalized beyond this exact setup.

### Follow-up 12 (mechanism investigation): is it mark COUNT, or marking the TARGET specifically?

Follow-up 11 established THAT grounding hurts; this asks WHY, per HANDOFF.md's explicit next step.
`scripts/mark_density_ablation.py`, `results/raw/mark_density_ablation.jsonl`. Restricted to the 61
cases where SAM3 correctly found all 4 objects (the only cases where "mark some but not others" is a
coherent manipulation). Four conditions per case, same frozen question + "I have marked N detected
object(s)..." sentence in all marked conditions: **NONE** (no marks, replicates Follow-up 11's
ungrounded condition), **DECOY_ONLY** (mark only the correct-answer object), **OTHERS_ONLY** (mark the
3 WRONG objects, leave the correct answer unmarked), **ALL** (mark all 4, replicates Follow-up 11's
grounded condition).

**Result (high-contrast cases, n=40 each condition, paired McNemar vs. NONE):**

| condition | correct rate | vs. NONE |
|---|---|---|
| NONE (no marks) | **85.0% [CI 70.9,92.9%]** | — |
| DECOY_ONLY (mark only the right answer) | 50.0% [CI 35.2,64.8%] | 14 regressions, 0 improvements, p=0.00012 |
| OTHERS_ONLY (mark only the wrong answers) | 62.5% [CI 47.0,75.8%] | 9 regressions, 0 improvements, p=0.0039 |
| ALL (mark everything) | 55.0% [CI 39.8,69.3%] | 13 regressions, 1 improvement, p=0.0018 |

**All three marking conditions significantly hurt relative to no marking — including marking ONLY the
correct answer, which hurts as much as or more than marking everything (DECOY_ONLY has the strongest
effect, p=0.00012).** This rules out "visual clutter from irrelevant marks distracts from an unmarked
correct answer" as the primary mechanism, since DECOY_ONLY has no irrelevant marks and still regresses
hardest. The more precise, narrower claim this supports: **drawing an explicit visual marker on the
correct-answer object itself is sufficient to make this VLM less likely to name it correctly**,
independent of how many other objects are also marked.

**A single exploratory spot-check (not part of the 244-row statistical result, flagged as such) found
a further nuance worth noting but NOT yet confirmed at scale:** on one case, drawing a box around the
decoy caused a wrong answer when the question text did NOT mention marks at all, but the SAME marked
image produced the correct answer once the question text explicitly referenced "I have marked N
detected object(s)." This is suggestive that an unexplained visual artifact (a box the model isn't told
the meaning of) may be part of the mechanism — but the main 244-row result (Follow-up 12 above) already
includes the mark-explanation sentence in every marked condition and STILL finds a significant
regression, so this nuance does not explain the whole effect and should not be treated as a full
mechanism account. The honest state: grounding hurts, marking the target specifically is sufficient to
cause this, and the full "why" (attention competition between a visual marker and the shape/color
recognition needed to answer, or something else) is NOT YET DETERMINED.

### Follow-up 13 (cross-model replication of the grounding-hurts finding): does it generalize?

The single most important remaining gap after Follow-up 11 (HANDOFF.md step 2): does the
grounding-hurts effect hold on a model besides Qwen2.5-VL-3B, or is it Qwen-specific?
`scripts/grounding_ablation_crossmodel.py`, `results/raw/grounding_ablation_llava_ov.jsonl`. Identical
80-case construction, identical SAM3 detections and magenta marks, run against
`llava-hf/llava-onevision-qwen2-0.5b-ov-hf` (the same second model family used in earlier cross-model
replications).

**Result, restricted to the 61/80 cases where SAM3 correctly marked the decoy:**

| condition | correct rate |
|---|---|
| Ungrounded, overall | 31.1% [CI 20.9,43.6%] |
| Grounded, overall | 19.7% [CI 11.6,31.3%] |
| Ungrounded, high-contrast | 47.5% [CI 32.9,62.5%] |
| Grounded, high-contrast | 30.0% [CI 18.1,45.4%] |
| Both conditions, low-contrast | 0.0% [CI 0.0,15.5%] |

Paired comparison: 11 cases regressed from correct-ungrounded to wrong-grounded, 4 improved the other
way (McNemar p=0.118 — **not statistically significant at this sample size**, though the direction
matches Qwen2.5-VL-3B's result and the regression count exceeds the improvement count by a similar
ratio, ~2.75:1 here vs. 13:1 for Qwen).

**Honest interpretation: the DIRECTION of the effect replicates (grounding reduces accuracy on both
models), but the cross-model result does NOT reach statistical significance on its own at n=61.** This
is weaker evidence than Qwen2.5-VL-3B's clean p=0.0018 result, not a clean independent confirmation.
Two honest readings are both consistent with this data and neither is preferred by the evidence alone:
(a) the effect is real and general but LLaVA-OV-0.5B's lower overall accuracy (31.1% vs 55.7%
ungrounded) leaves less room/fewer discordant pairs to detect it cleanly at this sample size, or
(b) the effect is partly Qwen-specific and LLaVA-OV-0.5B shows a smaller or noisier version of it. A
larger sample (more cases) or a 3rd, higher-performing model family would be needed to distinguish
these — NOT done this session. This result should be reported as "directionally consistent but not
independently significant," not as a second confirmed replication.

### Follow-up 14 (resolves Follow-up 13): larger sample confirms cross-model significance

Follow-up 13 left an explicit open question: is the LLaVA-OV-0.5B non-significance (p=0.118) a real
power/sample-size issue, or does it reflect genuine Qwen-specificity? Added 4 new, genuinely distinct
base layouts (`ads/scene_graph/layouts.py`: L4-L7, different object arrangements, not re-seeds of L0-L3
since `make_layout_scene` does not vary position by seed) and reran both `grounding_ablation.py` and
`grounding_ablation_crossmodel.py` (resumable, so only the new combos were computed). Valid
(layout, predicate) combos went from 10 to 26 (all 16 new combos passed the pre/post-edit unique-winner
check), expanding the SAM3-found-decoy subset from n=61 to **n=157 per model**.

**Result — the question is resolved, in favor of generality:**

| model | condition | correct rate (n=157) | McNemar p vs. ungrounded (high-contrast, n=104) |
|---|---|---|---|
| Qwen2.5-VL-3B | ungrounded | 56.1% [CI 48.2,63.6%] (84.6% high-contrast) | — |
| Qwen2.5-VL-3B | grounded | 36.3% [CI 29.2,44.1%] (54.8% high-contrast) | **p=3.7e-8** |
| LLaVA-OneVision-0.5B | ungrounded | 32.5% [CI 25.7,40.2%] (49.0% high-contrast) | — |
| LLaVA-OneVision-0.5B | grounded | 17.8% [CI 12.6,24.6%] (26.9% high-contrast) | **p=3.4e-5** |

**With ~2.6x the sample size, LLaVA-OneVision-0.5B's result is now clearly, independently
significant** (p=3.4e-5 on high-contrast, vs. the earlier non-significant p=0.118 at n=61). This
resolves Follow-up 13's open question: the earlier non-significance was a power/sample-size issue, NOT
evidence of Qwen-specificity. **The grounding-hurts-reasoning effect is confirmed on two architecturally
distinct VLM families with strong statistical support on both.** This is now the project's best-
supported cross-model claim. (Results stored in the same `results/raw/grounding_ablation.jsonl` and
`results/raw/grounding_ablation_llava_ov.jsonl` files, appended via the scripts' resumable design;
the original n=80/n=61 subset is preserved as `results/raw/*_n80_original.jsonl` for comparison.)

### Follow-up 15 (mechanism, resolved): is it OVERLAP with the object, or just PROXIMITY/annotation?

Follow-up 12 showed marking the target specifically is the cause; this asks the natural next question
(HANDOFF.md step 2) — WHY does a marker cause this? `scripts/mark_style_ablation.py`,
`results/raw/mark_style_ablation.jsonl`. Marked ONLY the decoy (the strongest-effect condition from
Follow-up 12), varying the MARKER'S VISUAL RELATIONSHIP to the object across 5 styles, on the original
10-combo set (for direct comparability with Follow-up 12's numbers): **NONE** (no marker), **BOX_LABELED**
(original style: outline + number, touching/overlapping the object's rendered boundary),
**BOX_UNLABELED** (same outline, no number), **THIN_BOX** (thinner outline, no padding — still
overlapping the boundary), **ARROW_NEARBY** (a small arrowhead placed just OUTSIDE the object's
bounding box, pointing at it, NEVER overlapping the object's own rendered pixels).

**Result, high-contrast cases (n=40 per style), paired vs. NONE:**

| style | correct rate | vs. NONE (McNemar p) |
|---|---|---|
| NONE | **85.0% [CI 70.9,92.9%]** | — |
| BOX_LABELED (overlapping) | 50.0% [CI 35.2,64.8%] | p=0.00012 |
| BOX_UNLABELED (overlapping, no number) | 52.5% [CI 37.5,67.1%] | p=0.00024 |
| THIN_BOX (overlapping, thinner) | 47.5% [CI 32.9,62.5%] | p=0.00006 |
| ARROW_NEARBY (non-overlapping) | **77.5% [CI 62.5,87.7%]** | **p=0.375 (NOT significant)** |

**The mechanism is resolved: it is specifically about the marker OVERLAPPING/OCCLUDING the object's
own visual boundary, not about proximity, labeling, or being told "this object is relevant."** All
three box styles (labeled, unlabeled, thin) — which differ in label presence and line weight but all
touch/overlap the object's rendered pixels — hurt by nearly identical amounts (47.5-52.5%), while
ARROW_NEARBY — which conveys the same information ("this object is the one being pointed out") without
ever overlapping the object's pixels — is statistically indistinguishable from no marker at all
(p=0.375) and significantly better than BOX_LABELED directly (paired comparison, 11 cases where
ARROW_NEARBY was correct and BOX_LABELED was not, 0 the reverse, p=0.00098).

**This is a genuine mechanistic contribution, not just a replicated effect:** a VLM's ability to
correctly identify an object's attributes (here, color) for a relational question degrades when a
visual marker is drawn directly over/around that object's boundary, even though the marker conveys
exactly the same "this is the relevant object" information as a non-overlapping pointer would. This
suggests the marker interferes with the LOW-LEVEL VISUAL FEATURES the model uses to recognize the
object (plausibly by altering edge/boundary patterns the vision encoder is sensitive to), not with
the model's higher-level understanding of which object is being referenced. A practical implication
for the GO-claim's reframed contribution: set-of-marks-style grounding prompting (a widely used
technique) should prefer non-overlapping pointers (arrows, nearby labels) over bounding boxes drawn
on top of small/fine-grained objects, at least for this model family.

### Follow-up 16: a published active-search baseline (ZoomEye), run independently, under a hard deadline

With a real same-day deadline (user: "do how much ever can be done by 11:50 tonight"), the single
highest-value next step was closing the "no published active-vision baseline" gap named in every
previous version of this document. Cloned ZoomEye (Shen et al., EMNLP 2025,
github.com/om-ai-lab/ZoomEye) and got its official Qwen2.5-VL-3B-Instruct integration running against
the SAME 208-case benchmark used throughout Follow-ups 13-15, under real time pressure:
- Did NOT `pip install -e .` the upstream package (pins torch==2.6.0/torchvision==0.21.0, which would
  have broken this project's already-working torch 2.7.0 environment for every other model). Instead
  vendored the 6 needed files into `ads/models/vendor_zoomeye/`, rewrote their internal imports into
  this project's namespace, and made two further local patches: `attn_implementation="flash_attention_2"`
  -> `"sdpa"` (flash-attn not installed; building it from source was judged too time-risky under the
  deadline, and every other model in this project already runs on `sdpa`), and wrapped an unused
  LLaVA-specific import block in a try/except (only referenced inside method bodies of a class this
  project never instantiates). All three patches are documented inline in the vendored files and in
  `ads/models/zoomeye_runner.py`, and in the paper's own Limitations section -- not hidden.
- Smoke-tested on a clean scene (correct) and a decoy-inserted scene (correct) before committing to a
  full run. Ran the full 208-case batch via `tmux` + `Monitor`; completed in full, **zero errors**,
  real wall-clock ~13 minutes.

**Result: ZoomEye reaches 72.1% on high-contrast cases [n=104] but 0.0% on low-contrast cases [n=104] --
the SAME qualitative pattern as every other method tested.** On the original 80-case subset (for direct
comparison with the Table 2-equivalent baseline audit), ZoomEye's overall rate (36.2%) is close to the
raw direct prompt's overall rate on that same subset (42.5%) -- i.e. a real, independently-run,
published active-search method does not outperform the simplest baseline on this construction, and
does not close the low-contrast gap either. This is now in `results/raw/zoomeye_baseline.jsonl`, added
to `scripts/aggregate.py`'s `table_zoomeye()`, and written into `paper/sec/6_sam3.tex` as additional
evidence for the F2/F3 NO-GO-on-the-original-hypothesis conclusion (not a new reversal -- it reinforces
the existing NO-GO on the pixel-collision hypothesis specifically, it does not touch the separate GO
on the grounding-overlap mechanism finding).

### Follow-up 17: ActiveScope (ICML 2026) vs matched direct answering, Qwen3-VL-4B-Instruct

Second published training-free method, run on the same 208 cases (`scripts/activescope_baseline.py`,
`results/raw/activescope_baseline.jsonl`, 0 errors). Backbone is Qwen3-VL-4B (the official release
targets Qwen3-VL), so BOTH conditions use that backbone; not comparable to the Qwen2.5-VL numbers.
Needed a second venv (`.venv_as`, transformers 4.57.1; torch 2.7+cu128 reused): the repo's hooked
forward re-implements Qwen3-VL internals and breaks on transformers 5.16 (`get_image_features` unpack
error). Local patches: declare `mm_token_type_ids` in `prepare_inputs_for_generation_new`; inert
`decord` stub. Upstream has no LICENSE -> vendor dir git-ignored.
**Result:** high-contrast direct 83.7% vs ActiveScope 71.2% (21 regress vs 8 improve, McNemar p=0.024);
low-contrast 0%/0%. 73/208 cases had no extracted target (no crop), 135 localized one region.
No mechanism analysis done. Reinforces the NO-GO on a new acquisition method for the original
hypothesis; does not change the GO on the marker-overlap finding.

### Follow-up 18: DeepEyes-7B (ICLR 2026) on the 208 cases
`scripts/deepeyes_baseline.py`; 0 errors. High-contrast 87.5% vs 3B direct 84.6% (McNemar p=0.63, descriptive: 7B vs 3B); low-contrast 0%; tool used on 50.5% of cases. Another published method that does not beat direct answering or touch the low-contrast floor; NO-GO on a new acquisition method for the original hypothesis is unchanged.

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
- **Why this is NO-GO, not REDESIGN-leaning:** the whole point of TASK_LIST's Gate F2 is to check
  whether a strong existing baseline already solves the problem before investing in a new method. SAM3
  + trivial symbolic recompute does: 76.2% on the original grid, 87.5% once the one degenerate
  (literally-invisible, zero-signal) cell is excluded, with the remaining misses cleanly explained by
  ordinary detection-sensitivity limits (score exactly 0.0, confined to the smallest/faintest
  combinations, no hidden dead zone at higher size/contrast). Follow-up 9 was specifically designed to
  find a broader adversarial gap and did not find one — detection scores rose smoothly and
  monotonically with size and contrast, the signature of a well-calibrated detector hitting a genuine
  floor, not an exploitable blind spot. Building a new coverage-aware acquisition method (CA-BVV) to
  chase a residual explained by "the object is sometimes too faint/small to see," when a trivial
  existing detector+recompute pipeline already handles everything else, is exactly the "manufactured
  novelty" TASK_LIST sec.0/sec.6.3 explicitly warns against, and matches CLAUDE.md sec.5's own
  definition of NO-GO: "if only the known small-object/zoom phenomenon remains... preserve a rigorous
  negative-result archive instead of writing unsupported CVPR claims."
- **What keeps this from being an unconditional/universal NO-GO claim** (stated for honesty, not to
  walk back the decision): only 1 detector (SAM3) and 2 of the required >=3 VLM families were tested;
  a different detector/model combination might behave differently. Still one toy synthetic scene family
  — a more realistic domain might shift where the sensitivity floor sits (though SAM3, unlike
  Florence-2, is NOT obviously domain-mismatched, being a general-purpose segmentation foundation
  model). These are real scope limits on the NO-GO claim's generality, not open questions that would
  flip the decision back toward GO absent new evidence.
- **Follow-ups 10-11 change this conclusion.** The NO-GO above is correct FOR A SYSTEM THAT BYPASSES THE
  VLM'S OWN REASONING (symbolic recompute from detections, as in Follow-ups 6 and 8-9). But TASK_LIST's
  actual proposed system (CA-BVV, sec.6.3) requires the VLM itself to output ANSWER/CLARIFY/NO_MATCH.
  Follow-up 10's first attempt at testing this was confounded (a visual marker-color bug); Follow-up 11
  is the corrected, trustworthy version, and it still supports the same qualitative conclusion with
  different numbers: a VLM shown CORRECT, explicitly-marked SAM3 detections does NOT reliably answer
  better than without grounding — and on high-contrast cases, grounding SIGNIFICANTLY HURTS accuracy
  (85.0% ungrounded -> 55.0% grounded, p=0.0018, restricted to cases where SAM3 correctly marked the
  decoy). On low-contrast cases both conditions are at floor (0%). This is evidence of a genuine
  reasoning-level gap that detection quality alone cannot fix — and the specific finding that explicit
  visual marking can make relational reasoning WORSE is a novel, surprising, and more precise result
  than the original hypothesis, worth investigating further (why does marking hurt? mark density?
  visual clutter? something specific to this model's attention over marked regions?).
- **Revised decision: GO, but on a narrower and more precise claim than the original.** The paper-worthy
  finding is NOT "VLMs have exploitable pixel-level collision blind spots" (NO-GO, per Follow-ups 1-9) —
  it is **"grounding a VLM with correct, explicit object detections does not reliably fix (and on
  high-contrast cases, significantly worsens) its relational/referential answer accuracy, even though a
  dedicated detector can find the relevant object"** — a reasoning/attention-under-visual-marking gap,
  not a perception gap, and distinct from (more specific and surprising than) the original pixel-
  collision hypothesis. This is now verified with real models, real SAM3 detections, real Wilson CIs,
  a CLEAN, bug-fixed, same-question controlled ablation (Follow-up 11), a mechanism finding isolating
  target-marking as the specific cause (Follow-up 12), AND cross-model confirmation with strong
  statistical support on two architecturally distinct VLM families (Follow-up 14, p=3.7e-8 and
  p=3.4e-5) — not the confounded Follow-up 10 numbers, which are explicitly flagged as superseded.
- What would still need to happen before a full CVPR submission (NOT done this session, explicit scope
  limits): a 3rd model family for even broader confidence (2 is above TASK_LIST's minimum single-family
  bar but short of its >=3 target); an even deeper mechanistic account at the representation level (why
  does a marker overlapping the object's boundary disrupt recognition — attention competition in the
  vision encoder? edge-feature interference? Follow-up 15 identifies WHERE the effect lives — overlap
  vs. proximity — but not the underlying neural mechanism, which would need activation-level analysis,
  not done this session); and the fine-grained statistics/ablation matrix (A01-A24) TASK_LIST
  specifies. This pilot establishes the core phenomenon is real, replicates after a confound was found
  and fixed, survives the strongest baseline tried, has cross-model statistical confirmation on 2
  families, AND has a clean behavioral mechanism result (overlap, not proximity or labeling, is the
  cause) — a substantially more complete and rigorous result than this session started with, with a
  real, actionable, falsifiable mechanistic claim (non-overlapping pointers largely avoid the effect).
  A full written manuscript with theory and the complete ablation matrix has not yet been produced.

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
