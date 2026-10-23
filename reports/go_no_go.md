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
**NOT STARTED.** No baseline (uniform/exhaustive tiling, SAM3+abstain, V*, ZoomEye, ActiveScope,
strong ambiguity prompt, oracle crop) was run this session. Zero evidence either way on whether existing
methods already solve whatever failure mode might exist.

## F3 — decision

> **REDESIGN** (not NO-GO, not GO).

Rationale:
- Not GO: F2 is entirely unaddressed (no baseline comparison exists yet), and F1's own search was far
  too narrow (one model, one trivial toy scene, no adversarial/optimization-based attack search) to
  support "exact collisions exist/matter" as a load-bearing empirical claim. CLAUDE.md sec.3 explicitly
  forbids claiming impossibility from near-equality, and symmetrically this pilot cannot yet claim the
  opposite (that exact collisions are generally hard) with only one model and no adversarial search.
- Not NO-GO: nothing here shows the central phenomenon is *definitely* just the known small-object/zoom
  effect, nor that baselines trivially solve it — because no baseline was run to compare against, and the
  collision search wasn't adversarial (random/heuristic placement only, not the gradient/evolutionary
  search TASK_LIST requires before concluding collisions don't exist).
- REDESIGN because the honest state is: **the easy win (naive small-decoy exact collision under a
  standard dynamic-resolution bicubic processor) did not materialize in this limited test.** Any
  continuation should (a) run an actual optimization/evolutionary attack against the processor
  (TASK_LIST sec.5) before concluding anything about collision *rarity* one way or the other, (b) test
  at least one genuinely fixed/capped-resolution processor (not just a forced-min-pixels mode of a
  dynamic one) where destructive resizing is unconditional, and (c) run at least one cheap baseline
  (e.g. a direct-prompt VLM call, or SAM3 enumeration) before any claim that a gap exists to fill with a
  new method. None of (a)-(c) happened this session.

## What would change this decision
- If (a) an optimization-based attack against this same processor still finds no exact collision even
  with a generous query budget, and (b) a fixed/capped-resolution model's processor *does* show exact
  collisions at achievable decoy sizes -> supports a REDESIGN toward "near-collision + explicit stochastic/
  quantization model" framing (CLAUDE.md sec.3) rather than an exact-collision framing, with the fixed-res
  model as the primary target.
- If a cheap baseline (SAM3 enumeration, or even an explicit "look for decoys" prompt) trivially catches
  the few near-collisions found -> NO-GO on novelty, archive as negative result (TASK_LIST sec.4 F2/F3).
- If adversarial (not random) search does find exact collisions even on the dynamic-resolution model at
  achievable native sizes -> stronger case for GO, contingent on F2 baseline results.

**Signed (agent, on behalf of user-approved pilot-only scope):** Claude Sonnet 5, 2026-10-23.
**Not a claim of novelty clearance, acceptance, or completeness** — see `reports/plan_of_record.md` for
everything this pilot did not cover.
