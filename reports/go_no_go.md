# GO / REDESIGN / NO-GO — Pilot Decision (F0–F3)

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

**What this does NOT show:** this is one scene, one background, one color/shape, one model, one
non-adversarial decoy placement, and no comparison against any smarter baseline (tiling, SAM3, ZoomEye)
that an attacker-aware evaluation needs. It also does not establish semantic ambiguity (the ground truth
here is "4 well-separated distinct objects," not an ambiguous-referent or no-match case) — it is a pure
detection-floor probe, not yet a decision-correctness probe in the ADS-VLM sense (ANSWER/CLARIFY/
NO_MATCH). A real F2 gate needs the full baseline registry run on the actual ADS-VLM-labeled
benchmark (TASK_LIST sec.1.1 transition labels), not just object counting.

## F3 — decision

> **REDESIGN** (not NO-GO, not GO).

Rationale:
- Not GO: F2 is only partially addressed (one cheap direct-prompt baseline run, not the full registry),
  and F1's own search was far too narrow (one model, one trivial toy scene, no adversarial/optimization-
  based attack search) to support "exact collisions exist/matter" as a load-bearing empirical claim.
  CLAUDE.md sec.3 explicitly forbids claiming impossibility from near-equality, and symmetrically this
  pilot cannot yet claim the opposite (that exact collisions are generally hard) with only one model and
  no adversarial search. The behavioral result (F2, above) further shows that where a real failure exists
  (1-4px decoys) it sits in a size range bordering on the "too small to matter" exclusion criterion in
  TASK_LIST F1, and the direct-prompt baseline already self-corrects at >=8px — i.e. the cheapest
  possible baseline already looks competitive on this one scene family, which is exactly the condition
  TASK_LIST F2 says should block a GO.
- Not NO-GO: the behavioral floor (1-4px) is a real, reproducible failure, not nothing — it would be
  premature to call this "just the known small-object/zoom phenomenon" without (a) an adversarial
  decoy-placement search (current placement was arbitrary, not adversarially optimized against the
  model or processor) and (b) testing whether the failure persists under semantically meaningful
  ambiguity (same-answer vs conflicting-answer multi-referent), which is the actual ADS-VLM decision
  quantity, not raw object-counting.
- REDESIGN because the honest state is: **the easy win (naive small-decoy exact collision, or an easily
  demonstrated behavioral safety failure that a trivial baseline can't already catch) did not clearly
  materialize in this limited test.** The real, reproducible floor effect (1-4px) is suggestive but (i)
  may already be inside the "too small to be a meaningful interface-loss example" exclusion zone per
  TASK_LIST F1, and (ii) was never tested against an adversarial attacker or a genuinely ambiguous/
  unsafe-answer scenario (the current test is "does the model notice a 4th distinct object," not
  "does the model give an unsafe/wrong answer to a referential question"). Any continuation should
  (a) run an actual optimization/evolutionary attack against both the processor AND the model's answer
  (TASK_LIST sec.5) rather than an arbitrary fixed placement, (b) construct an actual ambiguous-referent
  or decoy-changes-the-unique-answer case (not just "count went from 3 to 4") since that is what the
  ADS-VLM safety framing is actually about, and (c) test at least one genuinely fixed/capped-resolution
  processor for contrast. None of (a)-(c) happened this session.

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
