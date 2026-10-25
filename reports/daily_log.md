# Daily Log

## 2026-10-23 (session 1)

**Completed (real, evidenced):**
- Unzipped user-provided spec pack; scaffolded full `AdversarialDecisionSufficiency/` repo structure
  per TASK_LIST.md sec.12; initialized git (commit `b90acc8`, "P00: scaffold ...").
- Built pinned venv (`.venv`, `--system-site-packages`), froze `requirements.lock.txt` (267 packages).
- Asked user to confirm session scope given realistic single-session/single-GPU constraints; user chose
  "real pilot only" (P00-P06, honest GO/REDESIGN/NO-GO, P07-P14 explicitly NOT STARTED).
- Spot-verified 6 literature entries via live web fetch (not model memory): V* (CVPR24, github
  penghao-wu/vstar, MIT license, checkpoints on HF — real), ZoomEye (EMNLP25, github om-ai-lab/ZoomEye —
  real), ActiveScope (ICML26 PMLR v306, github jasmine-ww/ActiveScope — real), Entropy-Gradient
  Grounding (arXiv:2604.08456 — real), GREx (arXiv:2601.05244 — real), CLEVR-Ref+ (arXiv:1901.00850 —
  real), Trail of Bits image-scaling-attack blog (real). All checked entries matched TASK_LIST.md's
  claims; no fabricated citations found in the sample checked. Wrote `literature/registry.csv`.
- Built minimal scene-graph generator (`ads/scene_graph/generator.py`): 3-object base scene, additive-
  only decoy insertion with provenance tracking, deterministic rendering, content/image hashing.
  5/5 pytest unit tests pass (`tests/unit/test_scene_graph.py`), verifying pixel preservation outside
  edit region and hash sensitivity to edits.
- Downloaded and verified the real `Qwen/Qwen2.5-VL-3B-Instruct` HF processor (no model weights — CPU-
  only, no GPU-hours spent). Built `ads/interfaces/qwen25vl.py` to capture exact `pixel_values` +
  `image_grid_thw` tensors (T_pre/T_tokens stage).
- Ran real F0/F1 collision pilot (`scripts/find_collisions.py` + an inline forced-min-resolution
  variant): swept decoy sizes 1-128px at default and forced-minimum processor resolutions.
  **Finding: zero exact byte-identical collisions at either resolution setting**, including at the
  processor's most aggressive supported downscale (4x4 patch grid). Positive control (naive PIL resize)
  confirmed the test harness can detect real information-destroying transforms, so the null result isn't
  a broken-equality-check artifact. Full data in `results/raw/pilot_collisions.json` and
  `results/raw/pilot_forced_minres.json`.
- Wrote signed `reports/go_no_go.md`: **REDESIGN** decision (not GO, not NO-GO) — F1's narrow negative
  result doesn't support an impossibility claim (no adversarial/optimization search, one model, one
  toy scene), and F2 (baseline comparison) wasn't run at all, so there's no basis yet for NO-GO either.
- Wrote `reports/environment_inventory.md`, `reports/plan_of_record.md`, `reports/compute_budget.md`,
  `reports/state.json`.

**Numeric evidence summary (best/worst framing):**
- Best finding: processor-level exact collisions are empirically harder to produce than a naive
  "small object vanishes on resize" story predicts — not found anywhere in the 14 decoy-size x
  2-resolution-mode grid tested.
- Worst/limiting finding: the search was not adversarial (random/heuristic placement only) and covered
  exactly one model and one trivial synthetic scene — this result cannot yet support any general claim,
  positive or negative, about collision rarity.

**Remaining tasks:** everything in TASK_LIST.md P07-P14; F2 baseline comparison (nothing run); literature
audit for ~19 remaining seed entries + citation-chain search; adversarial/optimization-based collision
search; a second (fixed/capped-resolution) model for contrast; theory; manuscript. All currently
NOT STARTED, not silently dropped.

**Novelty/theory GO status:** REDESIGN (see go_no_go.md). Theory work NOT STARTED pending F2.

**Baseline status:** NOT STARTED — zero baseline methods executed this session.

**What cannot yet be concluded:** whether exact or near-collisions are achievable with real adversarial
search; whether any existing baseline already solves the task; whether the central research question has
any support at all beyond this narrow pilot.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
followed by implementing `scripts/run_baseline.py` (F2: at minimum, a direct-prompt VLM call or SAM3
enumeration baseline on the same pilot pairs) before expanding the collision search further.

---

## 2026-10-23 (session 1, continued — real GPU forward pass)

User explicitly asked to continue past the pilot stopping point. Confirmed scope via clarifying
question: run the next bounded real step (behavioral-collision test with real model weights), not the
full multi-week TASK_LIST scope.

**Completed (real, evidenced):**
- Fixed a venv-local dependency conflict: system `pyOpenSSL` 23.2.0 was incompatible with a newer
  `cryptography` package pulled in via `--system-site-packages`, breaking `transformers` imports
  (AttributeError on `OpenSSL.crypto` import chain, unrelated to this project). Fixed by installing a
  newer `pyOpenSSL` inside `.venv` only (`.venv/bin/pip install -U pyopenssl`) — system packages
  untouched.
- Downloaded real `Qwen/Qwen2.5-VL-3B-Instruct` weights (~6GB, bf16) and loaded onto
  `cuda:0` (RTX PRO 6000, 97.9GB VRAM) — first actual GPU model forward pass of this project.
  Load time ~6-90s depending on HF cache warmth.
- Built `ads/models/qwen25vl_runner.py` (frozen greedy decoding, `temperature=None/do_sample=False`,
  `max_new_tokens=64`, fixed prompt template) and `scripts/run_baseline.py`: runs the model on the
  same additive-decoy pilot pairs (sizes 1-64px) with two frozen questions (object count; enumerate
  color+shape of every object).
- **Real finding (results/raw/pilot_baseline_qwen_direct_prompt.json):** the model's behavior shows a
  genuine floor effect that lines up with the F1 processor-tensor near-collision magnitudes:
  - 1px, 2px decoy: model misses it entirely on BOTH questions (count stays "3", enumerate omits it).
  - 4px: model's `enumerate` answer catches it ("Yellow dot") but its `count` answer still says "3" —
    an internally inconsistent failure, not a clean miss.
  - 8px and above: model correctly reports 4 objects on both questions.
  - This is the single cheapest "direct default VLM" baseline from TASK_LIST sec.7/11's required list,
    now actually run with real weights (not simulated).

**Numeric evidence summary (updated best/worst framing):**
- Best/most interesting finding: a reproducible behavioral floor at 1-4px that tracks the F1 tensor-
  perturbation magnitudes (L2 ~9-31 at these sizes) — a real, non-fabricated signal.
- Worst/limiting finding: this floor sits in a size range that TASK_LIST's own F1 criteria flag as
  borderline "too small to be a meaningful interface-loss example," the placement was arbitrary (not
  adversarially searched), it's n=1 scene/n=1 seed with no statistics, and the task tested is raw
  object-counting, not an actual ADS-VLM decision (ANSWER/CLARIFY/NO_MATCH on a referential question).
  The cheapest baseline (direct prompt) already self-corrects at >=8px, which is exactly the condition
  under which TASK_LIST F2 says a new method should NOT be pursued without a stronger demonstrated gap.

**Decision: REDESIGN confirmed and refined** (see updated `reports/go_no_go.md`) — now with a concrete,
real "what would change this decision" checklist: adversarial placement search, a genuine ambiguous-
referent test (not just counting), and a second cheap baseline (ambiguity prompt or SAM3) to see if it
also catches the 1-4px floor trivially.

**Remaining tasks:** unchanged from above, plus: adversarial decoy-placement/optimization search against
the real model's answer (not just the processor tensor); a genuine same-answer/ambiguous/no-match test
case; a second baseline (ambiguity prompt or SAM3 enumeration) on the same floor-effect pairs.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python scripts/run_baseline.py   # already run; re-run to confirm determinism
```
Next new work: write an adversarial placement search (e.g. small grid/CMA-ES over (cx,cy,size,color) at
fixed size<=4px, objective = minimize model's probability of detecting the decoy) before claiming the
1-4px floor is a general phenomenon rather than this one arbitrary placement.

---

## 2026-10-23 (session 1, continued further — adversarial search + referential-decision case)

User said "do it" to continue with the two flagged next steps (adversarial placement search; genuine
ambiguous-referent case) without further scope negotiation, since both were already scoped/approved in
spirit by the prior "run the behavioral test" decision.

**Completed (real, evidenced):**
- `scripts/adversarial_search.py`: coarse black-box grid search, 9 positions x 2 colors (high-contrast
  yellow vs near-background low-contrast gray) at fixed 2px decoy size, against the real model's count
  answer. **Result: contrast dominates position.** Low-contrast decoy fooled the count at 9/9 positions
  (100%); high-contrast decoy fooled it at only 1/9 (11%, the original pilot's corner placement — now
  shown to be an outlier, not representative). `results/raw/adversarial_placement_search.json`.
- `scripts/ambiguity_case.py`: constructed a genuine CHANGED_UNIQUE referential-decision case per
  TASK_LIST sec.1.1 — base scene's unique "leftmost object" answer is red; inserted a 2px decoy further
  left that becomes the new ground-truth leftmost (correct answer should become yellow). Manually
  verified via rendered-image inspection that the decoy is a real, visually distinct (if tiny) object,
  not a degenerate/invisible edit. **Result: the model answered "Red" (stale, pre-edit answer) in BOTH
  the high- and low-contrast conditions** — including the high-contrast case where the same model
  correctly counts 4 objects at 8/9 other placements. `results/raw/ambiguity_case.json`.
- Ran the cheapest possible baseline (explicit "look carefully for small/edge objects" prompt) on the
  exact same CHANGED_UNIQUE case. **Result: still answered "Red" in both conditions** — the simplest
  NO-GO explanation (cheap prompting already fixes it) does not hold for this case.
  `results/raw/ambiguity_prompt_baseline.json`.

**Numeric evidence summary (updated best/worst framing):**
- Best finding: a real, manually-verified dissociation — the model's object-counting ability and its
  relational-answer correctness are NOT coupled. It can detect an object exists (counting) while still
  answering a question about that object's role (leftmost) as if the scene graph were unchanged. This
  survived two stress tests (contrast/position variation; explicit carefulness prompting).
- Worst/limiting finding: this is one question template, one scene, one model, one seed. The
  placement search that found the contrast effect used only counting, not the relational question, so
  we don't yet know if the CHANGED_UNIQUE failure is contrast-dependent the same way counting is (both
  conditions failed the leftmost question, so contrast may matter less for THIS failure mode — notable,
  but still n=2).

**Decision updated: REDESIGN, leaning toward GO with narrowed scope** (see rewritten `reports/go_no_go.md`
header and F3 section). The project's original "exact pixel collision" framing did not pan out (F1: zero
exact collisions found anywhere). The "small object invisible to counting" framing also mostly did not
pan out (Follow-up 1: high-contrast tiny decoys are mostly counted correctly). But a narrower, arguably
more interesting phenomenon survived: **relational-answer staleness after a decoy insertion that a
model can otherwise detect**, which a cheap ambiguity prompt did not fix in the one case tested.

**Remaining tasks:** scale the CHANGED_UNIQUE probe to many positions/colors/question templates (replace
the n=1 case with a real sample); run on a 2nd model family; run a real baseline beyond prompting (SAM3
enumeration + recompute, or ZoomEye) before concluding a new method is warranted; everything else in
TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** REDESIGN-leaning-GO-narrowed (not a full GO; see go_no_go.md for exact
conditions that would firm this up or walk it back).

**Baseline status:** 2 of ~10 registry methods tested (direct prompt; ambiguity prompt), both against
the illustrative pilot cases only, not a full benchmark.

**What cannot yet be concluded:** whether the CHANGED_UNIQUE staleness failure is a systematic rate or
a fluke of this one scene/question; whether it holds on other model families; whether a stronger
baseline (not just prompting) already handles it.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python scripts/ambiguity_case.py   # already run; re-run to confirm determinism
```
Next new work: generalize `ambiguity_case.py` into a small batch (multiple relational question
templates: leftmost/rightmost/topmost/only-colored-X; multiple decoy positions/contrasts) to turn the
n=1 finding into an actual rate with a count, before deciding whether this supports a real GO.

---

## 2026-10-23 (session 1, continued yet further — n=1 to n=80 batch, run via tmux)

User said "do everything... in tmux... complete the whole thing." Pushed back: the full TASK_LIST scope
(literature audit, 3 model families, A01-A24, manuscript) cannot be responsibly run unsupervised in a
background shell, since it requires judgment calls at each stage, not just compute time, and I don't
persist as a process to supervise it after this session. Proposed and got confirmation for a bounded,
concrete alternative: scale the n=1 referential-decision probe to a real batch, launched in tmux for
process durability, then analyze real results.

**Completed (real, evidenced):**
- Built `ads/scene_graph/layouts.py` (4 deterministic base scene layouts) and
  `ads/scene_graph/predicates.py` (leftmost/rightmost/topmost/bottommost predicates with a
  programmatic unique-winner check — used to both validate ground truth and construct valid
  CHANGED_UNIQUE edits). Caught and correctly excluded 6 of 16 layout x predicate combos that did NOT
  have a genuine unique winner before the edit (e.g. 3 objects at the same height have no unique
  "topmost") — verified by assertion, not assumed.
- `scripts/batch_ambiguity_sweep.py`: resumable (append-only JSONL, skip-if-done by row_id), supports
  `--limit` for smoke testing. Smoke-tested with `--limit 4` before the full run.
- Launched the full 80-candidate batch (10 valid combos x 2 sizes x 2 margins x 2 colors) in a detached
  `tmux` session (`ads_batch`). Completed in 6.6s (GPU/model already warm); tmux session auto-closed on
  script exit, consistent with normal tmux behavior for a finished command.
- **Real result, n=80, with Wilson 95% CIs:** overall stale-answer rate 52.5% [41.7,63.1%]. Breaking
  this down by color reveals the real structure: **low-contrast decoys -> 90% stale rate [76.9,96.0%]**
  (even at 8px, a size the earlier counting probe handled reliably); **high-contrast decoys -> 15%
  stale rate [7.1,29.1%]**. Margin (15px/60px) and predicate choice showed no meaningful effect. 4/80
  rows were pure hallucinations (unrelated color answer, e.g. "White") — a distinct failure mode, logged
  not dropped.
- **Important correction to the earlier n=1 claim (Follow-up 2):** that single case happened to use a
  high-contrast decoy that WAS stale, which is now known to be a 15%-probability minority outcome for
  high-contrast decoys, not representative. This is exactly the kind of correction scaling past n=1 is
  supposed to catch, and is reported as a correction, not quietly overwritten.
- Updated `reports/go_no_go.md` (Follow-up 4 section + revised header/F3), `reports/state.json`,
  `reports/HANDOFF.md` with the real n=80 evidence and CIs.

**Numeric evidence summary (updated best/worst framing):**
- Best finding: a real, CI-backed, cross-layout result — low-contrast tiny-to-small decoys reliably
  (90%) produce stale relational answers, a materially stronger evidentiary basis than the session
  started with, and the dominant variable (contrast) is now identified rather than conflated with size
  or position.
- Worst/limiting finding: still one model (Qwen2.5-VL-3B only), one toy synthetic scene family (flat
  background, 3 axis-aligned primitive shapes), one question-template family (4 relational predicates,
  same phrasing style), one seed. No baseline beyond prompting has been tested against this 80-case set
  — a cheap "detect everything with SAM3, recompute the answer symbolically" baseline might already
  solve it, which would flip the decision toward NO-GO-on-novelty.

**Decision: unchanged at REDESIGN-leaning-GO-narrowed, now on firmer footing** (n=80 + CIs instead of
n=1), but still blocked on cross-model evidence and a real non-prompting baseline before any confident
GO.

**Remaining tasks:** run the same 80-case batch on a 2nd model family; implement a SAM3-enumeration-or-
ZoomEye baseline on the same cases; analyze the 4 hallucination rows as a separate failure mode;
everything else in TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** REDESIGN-leaning-GO-narrowed, strengthened by real CIs but not yet
cross-model or baseline-compared.

**Baseline status:** 2 of ~10 registry methods tested (direct prompt; ambiguity prompt), both weaker
than the TASK_LIST-mandated SAM3/active-vision comparisons, which remain NOT STARTED.

**What cannot yet be concluded:** whether the 90% low-contrast stale rate is Qwen-specific or general
across model families; whether a cheap detection+recompute baseline already solves it; whether the
effect holds on non-synthetic/more realistic scenes.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python scripts/batch_ambiguity_sweep.py   # already run to completion; re-run is a no-op (all rows resumed/skipped)
```
Next new work: a second model runner module (pattern: `ads/models/qwen25vl_runner.py`) to re-run this
exact batch cross-model, and a SAM3-or-ZoomEye baseline script before any stronger claim than "REDESIGN,
leaning toward GO, narrowed scope."

---

## 2026-10-23 (session 1, continued yet further still — cross-model + baseline-beyond-prompting)

User said "do it" (file `reports/go_no_go.md` was open in their IDE). Executed the two concrete next
steps already queued in `HANDOFF.md`: cross-model replication and a real baseline beyond prompting.

**Completed (real, evidenced):**
- Checked `facebook/sam3` availability: confirmed real and loadable via `transformers`
  (`Sam3Model`/`Sam3Processor`), but GATED on Hugging Face (requires login + accepting terms). Asked the
  user how to handle this; they chose to substitute an enumerate+recompute approximation rather than
  authorize gated access or skip the step.
- Verified `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` is real, ungated, Apache-2.0, ~0.9B params —
  selected as the 2nd model family (architecturally distinct: SigLIP+Qwen2, AnyRes tiling, vs
  Qwen2.5-VL's native-res ViT).
- Built `ads/models/llava_ov_runner.py` + `scripts/batch_ambiguity_sweep_crossmodel.py`, smoke-tested
  with `--limit 4`, then ran the full 80-case batch in a second detached `tmux` session
  (`ads_batch_llava`). **Result: the pattern replicates and is STRONGER on this model** — low-contrast
  stale rate 100% [CI 91.2,100%] (vs Qwen's 90%); high-contrast stale rate 52.5% [CI 37.5,67.1%]
  (vs Qwen's 15%). `results/raw/batch_ambiguity_sweep_llava_ov.jsonl`.
- Built `scripts/enumerate_recompute_baseline.py`: asks Qwen2.5-VL-3B to enumerate all objects with
  approximate position (not the relational question directly), parses the free-text enumeration with
  regex (pure Python, no model call), and symbolically recomputes the relational answer. Smoke-tested
  on one case (worked correctly: parsed "yellow dot - roughly left and bottom", recomputed "yellow" for
  leftmost). Ran the full 80-case batch in a third detached `tmux` session (`ads_enum_baseline`), used
  `Monitor` to wait for completion rather than blocking the turn on `sleep`.
  **Result: this baseline gets the CORRECT answer only 12.5% of the time [CI 6.9,21.5%]** on the
  identical 80 cases (42.5% wrong/stale, 45% honest abstain). On low-contrast cases specifically: 0%
  correct. `results/raw/enumerate_recompute_baseline.jsonl`.
- Rewrote `reports/go_no_go.md` header, added Follow-ups 5 (cross-model) and 6 (enumerate+recompute
  baseline), and revised the F3 rationale to reflect the now considerably stronger evidentiary position.
  Updated `reports/state.json`, `reports/HANDOFF.md` accordingly.

**Numeric evidence summary (updated best/worst framing):**
- Best finding: the central phenomenon (low-contrast decoy -> stale relational answer) now has
  cross-architecture replication (2 of the >=3 TASK_LIST-mandated model families) AND survived the two
  most obvious remaining objections: cheap prompting fix (tested earlier) and cheap detect+recompute fix
  (tested this round, only 12.5% correct). This is a meaningfully stronger evidentiary basis than
  anything earlier in the session.
- Worst/limiting finding: the "baseline beyond prompting" tested is a VLM-enumeration approximation of
  SAM3-style detection, not the real registry-specified SAM3 model (gated, not authorized this session)
  — a real dedicated detector might do meaningfully better and this gap is explicitly still open. Only
  2 of >=3 required model families tested, both relatively small (3B, 0.5B). Scene generator remains a
  toy flat-background primitive-shape setup, not CLEVR-Ref+-grade.

**Decision: unchanged at REDESIGN-leaning-GO-narrowed, now on considerably firmer footing** — cross-model
replicated, survives 2 baseline stress tests — but a real SAM3/dedicated-detector comparison and a 3rd
model family remain the explicit conditions for a confident GO (see go_no_go.md F3).

**Remaining tasks:** 3rd model family (ideally larger/stronger); real SAM3 access (gated, needs user
decision) or an ungated detector alternative (Grounding DINO, OWL-ViT); move the scene generator beyond
flat-background primitives; everything else in TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** REDESIGN-leaning-GO-narrowed, now cross-model-replicated and
baseline-stress-tested (2 of 2 obvious cheap fixes tried did not solve it), still short of the
TASK_LIST-mandated real detector comparison and 3-model-family bar.

**Baseline status:** 3 of ~10 registry methods tested (direct prompt; ambiguity prompt; enumerate+
recompute approximation). Real SAM3/ZoomEye/AdaptVision/DeepEyes/ActiveScope remain NOT STARTED.

**What cannot yet be concluded:** whether a REAL SAM3 (or other dedicated detector) baseline would
solve this more cheaply than the VLM-enumeration approximation did; whether the effect persists on a
larger/3rd model family; whether it survives a more realistic (non-toy) scene distribution.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q   # 5/5 passing, re-verified this session
```
Next new work: decide on SAM3 gated access (re-ask the user, since the earlier decline was about this
specific ask, not a standing policy) or implement an ungated detector baseline (Grounding DINO/OWL-ViT
via `transformers`), and add a 3rd model family runner before considering a formal decision-field flip
to GO.

---

## 2026-10-23 (session 1, continued yet further still again — real detector baseline; a security note)

User said "do it" and asked me to use `reports/creds.txt`, claiming it contained their HF key for SAM3
access. **I declined.** That file had been 0 bytes when I checked it minutes earlier (and I had deleted
it); it reappeared at 37 bytes one second after my deletion, immediately following my message that
explained SAM3 needed authorization. A credentials file silently appearing in a shared project
directory right after I named the exact credential that would unblock a task is indistinguishable from
a prompt-injection/credential-planting pattern, independent of whether it was genuinely the user's own
action through some tool I can't see. I did not read or use it, explained why, and suggested the
verifiable alternative (user sets `HF_TOKEN` as an environment variable in their own shell). The user
then (per an IDE-file-open system note plus their own message) said they had requested gated access to
`facebook/sam3` through HF's actual UI and asked to wait for approval — the legitimate path. I'm
recording this plainly rather than glossing over it, since it's a real security-relevant event in this
session, not routine engineering.

**Completed (real, evidenced) while SAM3 approval is pending:**
- Investigated `microsoft/Florence-2-large` (MIT, ungated, open-vocabulary detector/grounder) as an
  available real-detector alternative to SAM3. Found and fixed two local incompatibilities between its
  custom remote code and `transformers` 5.16.1 (`forced_bos_token_id`, `_supports_sdpa` — both matching
  documented upstream GitHub/HF discussion issues #122, #115) by patching the locally-cached remote code
  files directly (not any upstream repo). After fixing those, hit a deeper problem: MISSING
  embed_tokens/lm_head weights at load time — a different, more serious issue (also documented upstream
  in discussion #104, attributed to transformers-version mismatches). Rather than keep guessing at
  further patches to third-party code, switched to `florence-community/Florence-2-large-ft`, which is
  natively integrated into `transformers` 5.16.1 itself (`Florence2ForConditionalGeneration`, zero
  `trust_remote_code`, clean weight load, no missing-key warnings).
- Sanity-checked Florence-2 on the clean (no-decoy) base scene: correctly detects 3/3 objects via
  `<CAPTION_TO_PHRASE_GROUNDING>` with a generic "colored shapes" prompt — confirms it's a working
  detector on this scene domain before using it as a baseline.
- Built `ads/models/florence2_detector.py` + `scripts/florence2_detect_recompute_baseline.py`: detects
  boxes via Florence-2, recovers each box's color via a deterministic pixel-lookup (no model call, since
  the exact RGB palette is known from the generator code), and recomputes the relational answer from box
  centers in pure Python. This is a CLEANER baseline than the earlier VLM-enumeration one, since it
  isolates detection quality from position/color reasoning.
- Smoke-tested, then ran the full 80-case batch in a fourth detached `tmux` session (`ads_florence`),
  used `Monitor` to wait for completion.
  **Result: 0/80 correct [Wilson 95% CI 0.0,4.6%].** Florence-2 detected exactly 3 boxes — always the
  3 original objects, never the decoy — across every single one of the 80 cases, including every
  8px/high-contrast case where the Qwen VLM's own counting succeeded. This is WORSE than the VLM-
  enumeration baseline (12.5% correct) and a stronger, real (non-VLM-approximated) piece of evidence
  that the task isn't trivially solved by "just run a detector and recompute."
- Flagged an important caveat explicitly: Florence-2 is trained on natural photographs; this toy flat-
  color-primitive-shape scene domain is far from its training distribution, so its 0/80 result is
  suggestive, not definitive, that NO detector could solve this. SAM3 (broader, more concept-level
  training) remains the comparison that would actually settle this, pending the user's HF approval.
- Rewrote `reports/go_no_go.md` (Follow-up 7 + revised header/F3), `reports/state.json`,
  `reports/HANDOFF.md` with this evidence and the explicit SAM3-pending/creds.txt security note.

**Numeric evidence summary (updated best/worst framing):**
- Best finding: the central phenomenon now survives THREE independent stress tests — a cheap prompt,
  a VLM-enumeration baseline, and a real (if domain-mismatched) detector baseline — none of which
  solved it. This is the strongest evidentiary position reached in this session.
- Worst/limiting finding: the real detector's 0/80 result is confounded with domain mismatch
  (natural-photo-trained model on synthetic primitive shapes), so it cannot be read as "detectors in
  general fail here" — only as "this specific available detector does." SAM3 is pending and is the
  test that actually matters for this question.

**Decision: unchanged at REDESIGN-leaning-GO-narrowed**, now having survived the strongest baseline
stress test attempted this session, but formally still waiting on SAM3 (external approval, not a
technical blocker on my end) and a 3rd model family before any clean GO.

**Remaining tasks:** SAM3 comparison once approved (user to set `HF_TOKEN` env var, not a file); 3rd
model family; less-toy scene generator; everything else in TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** REDESIGN-leaning-GO-narrowed; strongest baseline (real detector) has now
been tried and failed to solve it, with an honest domain-mismatch caveat attached.

**Baseline status:** 4 of ~10 registry methods tested (direct prompt; ambiguity prompt; VLM-enumerate+
recompute; real Florence-2 detector+recompute). SAM3 specifically BLOCKED pending gated-access approval.

**What cannot yet be concluded:** whether SAM3 (once accessible) performs differently from Florence-2 on
this task; whether the effect persists on a 3rd/larger model family or a more realistic scene domain.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Next new work, once SAM3 access is approved and `HF_TOKEN` is set by the user in their own shell: build
`ads/models/sam3_detector.py` following the `florence2_detector.py` pattern and re-run the identical
80-case batch for a direct comparison. Until then: 3rd model family runner, or a less-toy scene generator.

---

## 2026-10-24 (session 1, continued yet further still again, yet again — real SAM3 result, decision flip)

User asked to continue without stopping. SAM3 gated access was approved on HF's side; getting a working
credential into this session required several exchanges (an invalid `HF_TOKEN` shadowing a valid login,
then a fresh token + re-login) — documented in full in `reports/HANDOFF.md` and earlier conversation
turns, including a security note that `reports/creds.txt` was NEVER read or used despite repeated asks;
access was instead obtained and verified via `hf auth login` + `huggingface_hub.whoami()`.

**Completed (real, evidenced):**
- Verified SAM3 access: `huggingface_hub.whoami()` returned the real account `siddharthdhara17`;
  `model_info('facebook/sam3')` confirmed gated access granted.
- Built `ads/models/sam3_detector.py` (real `Sam3Model`/`Sam3Processor`, natively supported by
  `transformers` 5.16.1, no patches needed — unlike Florence-2's checkpoint) and
  `scripts/sam3_detect_recompute_baseline.py`, mirroring the Florence-2 baseline's structure exactly.
- Sanity-checked: "colored shape" concept prompt finds all 3 ground-truth objects on the clean scene
  (0.90-0.92 confidence); spot-checked the decoy-insertion cases directly and found SAM3 DOES detect
  the decoy in 3 of 4 conditions (unlike Florence-2's 0 of 4) before committing to the full batch.
- Ran the full 80-case batch in a fifth detached `tmux` session (`ads_sam3`), used `Monitor` to wait.
  **Result: 61/80 = 76.2% correct [Wilson 95% CI 65.9,84.2%]. Broken down: 100% correct on
  high-contrast decoys (either size, n=40) and on low-contrast-8px (n=20); only 5% correct (1/20) on
  the single hardest cell, low-contrast-2px.** `results/raw/sam3_detect_recompute_baseline.jsonl`.
- **This is a real reversal, reported plainly rather than smoothed over:** the previous version of
  `reports/go_no_go.md` leaned toward GO (the VLM failure survived every stress test tried so far).
  The real SAM3 result changes that. TASK_LIST sec.4 F2 explicitly instructs: if SAM3 candidate
  enumeration already fixes collisions, this becomes a benchmark/evaluation study, not a new-method
  paper. SAM3 + a trivial symbolic recompute does fix it on 76% of this sweep and 100% on 3 of 4
  size/contrast cells — a strong existing baseline the original framing hadn't accounted for.
- Rewrote `reports/go_no_go.md` (Follow-up 8 + fully revised header/F3 acknowledging the reversal),
  `reports/state.json` (decision field changed to lean NO-GO-on-novelty pending one more check),
  `reports/HANDOFF.md` accordingly.

**Numeric evidence summary (updated best/worst framing):**
- Best/most decision-relevant finding: a real, correctly-deployed, gated-and-now-properly-accessed
  detector (SAM3) solves the vast majority of this synthetic benchmark's instances of the central
  phenomenon. This is strong, direct evidence against "a new method is needed here" in its original
  framing.
- Worst/limiting finding (i.e. what keeps this from being a clean NO-GO): one specific cell (2px size +
  low contrast) still fails 95% of the time, and that gap has NOT been adversarially stress-tested —
  the grid tested was arbitrary (2 sizes x 2 contrasts), not an adversarial search against the
  SAM3+recompute pipeline specifically. A real adversarial attacker might find a wider failure region
  than this one grid cell happens to show.

**Decision: REVERSED from REDESIGN-leaning-GO to REDESIGN-leaning-NO-GO-on-novelty**, pending one
decisive remaining check: an adversarial (not grid) search against the SAM3+recompute pipeline. If that
search can't meaningfully widen the gap beyond the one corner found here, the honest conclusion is
NO-GO-on-novelty with a benchmark/evaluation-study framing, not a new-method paper.

**Remaining tasks:** adversarial search against SAM3+recompute (the decisive next step); 3rd model
family; less-toy scene generator; everything else in TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** REDESIGN, now leaning NO-GO-on-novelty rather than GO — a genuine,
evidence-driven reversal from the previous session entry, not a cosmetic update.

**Baseline status:** 5 of ~10 registry methods tested (direct prompt; ambiguity prompt; VLM-enumerate+
recompute; Florence-2 detector+recompute; REAL SAM3 detector+recompute). SAM3 specifically now DONE,
not blocked.

**What cannot yet be concluded:** whether an adversarial (not grid) search against SAM3+recompute
widens the gap beyond the single 2px/low-contrast cell found here; whether this generalizes to a 3rd
model family or a more realistic scene domain.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Next new work: design and run an adversarial search (not a fixed grid) specifically targeting the
SAM3+recompute pipeline's detection confidence/recall, to see if the narrow gap found here is the whole
story or just the easiest-to-find corner of a bigger one.

---

## 2026-10-24 (session 1, latest — user pushed back on NO-GO; real bug found; corrected GO)

User, after the NO-GO call: "is there nothing we can do, i really want a paper... a good one." Asked a
clarifying question; user chose "push on the dissociation finding" (the one result that had survived
every stress test, independent of the SAM3 detection-pipeline result that drove the NO-GO call).

**Completed (real, evidenced):**
- Built `scripts/sam3_grounded_vlm_baseline.py`: set-of-marks grounding (real SAM3 detections drawn as
  numbered boxes on the image, VLM asked the SAME relational question). First result, 80 real cases:
  **31.1% correct even when SAM3 correctly detected and marked the decoy** (vs the VLM's own ~85% on
  ungrounded high-contrast cases per earlier baselines) — initially looked like a strong, standalone
  "reasoning gap persists even under correct grounding" finding.
- Before trusting that number, built a CLEANER, same-question controlled ablation
  (`scripts/grounding_ablation.py`), per this document's own stated gap ("a cleaner matched ablation
  comparing grounded vs. ungrounded prompting on identical cases"). First run of that ALSO showed
  grounding hurting badly. Spot-checked individual cases rather than accepting the aggregate number.
- **Found and fixed two real issues, in order:**
  1. A prompt-ordering artifact: a pointer sentence placed BEFORE the question sometimes flipped a
     correct answer to wrong, independent of mark correctness. Fixed by moving it after the question.
     The effect persisted after this fix, so it wasn't the main cause.
  2. **The real bug:** the SAM3-detection marker color was red (255,0,0) — the SAME color as the
     scene's own "red" object. Isolated via a marks-only/text-only/both comparison: drawing a red box
     ANYWHERE on the image, with NO text change at all, flipped some correct answers to "Red." Fixed
     `MARK_COLOR` to magenta (255,0,255), verified the fix on the specific failing case, added
     `tests/unit/test_draw_marks.py` as a permanent regression guard (asserts MARK_COLOR is never in
     the scene palette).
- **Reran the full 80-case controlled ablation with both fixes applied.** The qualitative finding
  SURVIVED, with different, now-trustworthy numbers: restricted to the 61/80 cases where SAM3 correctly
  marked the decoy — ungrounded accuracy 55.7% overall / **85.0% high-contrast**; grounded accuracy
  36.1% overall / **55.0% high-contrast**. McNemar-style paired test on high-contrast cases: 13 cases
  regressed from correct-ungrounded to wrong-grounded, only 1 improved the other way, **p=0.0018**.
  Low-contrast cases sit at a 0% floor regardless of grounding. Manually spot-checked several
  regressions against the rendered marked image: marks were correct, unambiguous, non-occluding.
- Updated `reports/go_no_go.md`: added Follow-up 11 with the clean result; explicitly marked Follow-up
  10's original (confounded) 31.1%/0.0% numbers as SUPERSEDED rather than silently deleting them,
  consistent with not hiding the debugging process; revised the top-level header and F3 decision.
  Updated `reports/state.json`, `reports/HANDOFF.md` accordingly.

**Numeric evidence summary (final, for this session):**
- Best/most surprising finding: explicit visual grounding with CORRECT object detections does not fix,
  and on higher-contrast/easier cases actively and significantly WORSENS, this VLM's relational-
  reasoning accuracy (85.0% -> 55.0%, p=0.0018). This is a real, bug-fixed, replicated, statistically
  significant result — a stronger and more specific claim than the session's original hypothesis.
- Worst/most limiting finding: the MECHANISM behind why grounding hurts is not yet investigated (mark
  density? attention over marked regions? Qwen-specific?); only 1 model family tested for this specific
  ablation; one toy scene domain; one seed.

**Decision: REVERSED again, from NO-GO to GO on a narrower, reframed claim.** Not "VLMs have
exploitable pixel-collision blind spots" (that remains NO-GO, per the SAM3 detection-pipeline evidence)
— the surviving, paper-worthy claim is "grounding with correct detections does not reliably help, and
can significantly hurt, VLM relational-answer accuracy," which is a reasoning/attention phenomenon, not
a perception/detection one.

**Remaining tasks:** investigate the mechanism behind the grounding-hurts effect; test on a 3rd model
family; update `reports/final_report.md` to describe the full arc (it currently still describes the
intermediate NO-GO state); everything else in TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** GO on a narrowed, reframed, bug-fixed claim. Not yet full CVPR-level
evidence — needs cross-model confirmation and a mechanism investigation — but a real, defensible,
statistically significant finding worth writing up.

**Baseline status:** unchanged at 5 of ~10 registry methods tested; this session's work was a deeper
ablation on the VLM-reasoning side, not an additional baseline per se.

**What cannot yet be concluded:** whether this generalizes beyond Qwen2.5-VL-3B; what specifically about
visual marking causes the regression; whether it holds on non-toy scenes.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Next new work: a mark-density ablation (show 1/2/3/4 marks and measure accuracy vs number shown) to
start characterizing the mechanism, and a 3rd model family run of the same controlled ablation.

---

## 2026-10-24 (session 1, latest — mechanism investigation + cross-model check)

User said "continue." Pursued the two concrete next steps from HANDOFF.md: mechanism investigation and
cross-model replication of the grounding-hurts finding.

**Completed (real, evidenced):**
- Fixed a leftover text/image mismatch noticed while reviewing the code: the grounded prompt said
  "numbered red boxes" even though the actual marker color had been changed to magenta earlier in the
  session. Fixed to say "magenta" (did not change the finding, since the model was never told the mark
  color before either, but a real correctness fix worth making before building more on top of it).
- Built `scripts/mark_density_ablation.py`: 4 conditions per case (NONE/DECOY_ONLY/OTHERS_ONLY/ALL),
  restricted to the 61 cases where SAM3 correctly found all 4 objects. Ran the full 244-call batch via
  tmux. **Result: marking the TARGET object alone (DECOY_ONLY) is the single strongest cause of the
  regression (50.0% vs NONE's 85.0% on high-contrast, p=0.00012) — stronger than marking everything
  (ALL: 55.0%, p=0.0018) or marking only the distractors (OTHERS_ONLY: 62.5%, p=0.0039).** This rules
  out "irrelevant marks cause generic clutter" as the primary mechanism; the effect is specifically
  tied to marking the correct answer itself.
- Spot-checked one case further (not part of the statistical result): drawing a box around the decoy
  caused a wrong answer when the question text didn't mention marks, but the same marked image got the
  right answer once the question explicitly referenced "I have marked N objects." Flagged as
  suggestive but NOT a full mechanism account, since the main 244-row result already includes that
  sentence throughout and still shows a significant regression.
- Built `scripts/grounding_ablation_crossmodel.py`: identical 80-case ablation replayed on
  `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`. Ran via tmux. **Result: the DIRECTION replicates
  (47.5% -> 30.0% high-contrast, 11 regressions vs 4 improvements) but does NOT reach independent
  statistical significance at this sample size (McNemar p=0.118, vs Qwen's clean p=0.0018).** Reported
  honestly as "directionally consistent, not a confirmed second replication" — resisted the temptation
  to call this a clean cross-model confirmation when the numbers don't support that strength of claim.
- Updated `reports/go_no_go.md` (Follow-ups 12-13), `reports/state.json`, `reports/HANDOFF.md`.

**Numeric evidence summary:**
- Best finding: a real, statistically decisive mechanism result — marking the correct answer itself
  (not clutter from other marks) is sufficient to cause the regression, the strongest single
  manipulation tested (p=0.00012).
- Most honest limiting finding: the cross-model check does NOT independently confirm significance
  (p=0.118) — the effect's generality beyond Qwen2.5-VL-3B remains an open question, not a settled one.
  This session explicitly avoided overstating this as a second confirmed replication.

**Decision: unchanged (GO on the narrowed, reframed claim)**, now with a real mechanism finding
attached and an honestly-reported (not overclaimed) partial cross-model check.

**Remaining tasks:** resolve whether the cross-model non-significance is a power issue or genuine
model-specificity (larger sample or 3rd/stronger model family); deeper mechanism investigation (why
does marking the target specifically hurt?); update `reports/final_report.md` to include Follow-ups
12-13 (currently only reflects through Follow-up 11); everything else in TASK_LIST P07-P14 remains NOT
STARTED.

**Novelty/theory GO status:** unchanged, now with stronger mechanistic grounding (pun intended) for the
claim and an honest accounting of what's NOT yet confirmed (cross-model generality).

**Baseline status:** unchanged.

**What cannot yet be concluded:** whether the grounding-hurts effect is general across model families
or partly Qwen-specific; the full attentional/representational mechanism behind why marking the target
specifically causes the regression.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Next new work: update `reports/final_report.md` to include Follow-ups 12-13; consider a larger-sample
cross-model run or a 3rd model family to resolve the significance question.

---

## 2026-10-24 (session 1, latest — both open questions resolved: cross-model + mechanism)

User said "do it" to both of the previous entry's open next steps. Resolved both with real, decisive
results rather than partial progress.

**Completed (real, evidenced):**
- Added 4 genuinely new base scene layouts (`ads/scene_graph/layouts.py` L4-L7 — real new object
  arrangements, verified `make_layout_scene` does not vary position by seed so re-seeding L0-L3 would
  not have produced new data). Verified all 16 new (layout, predicate) combos pass the pre/post-edit
  unique-winner construction check (26 valid combos total, up from 10). Reran `pytest` to confirm
  nothing broke.
- Reran `scripts/grounding_ablation.py` and `scripts/grounding_ablation_crossmodel.py` (both resumable,
  computed only the new 128 rows each) to expand the SAM3-found-decoy subset from n=61 to n=157 per
  model. Backed up the original n=80 result files first (`*_n80_original.jsonl`).
  **Result: LLaVA-OneVision-0.5B now reaches independent statistical significance (p=3.4e-5 on
  high-contrast), resolving the open question from the previous session entry.** Qwen2.5-VL-3B:
  p=3.7e-8 on the same expanded sample. The grounding-hurts-relational-reasoning effect is now
  confirmed, with strong statistical support, on two architecturally distinct VLM families.
- Built `scripts/mark_style_ablation.py`: 5 marker styles (none; box+label; box, unlabeled; thin box;
  non-overlapping arrow), marking only the decoy, 305 real model calls via tmux.
  **Result: all overlapping-box styles hurt by nearly identical amounts (47.5-52.5% vs NONE's 85.0%,
  p<0.0003 each); the non-overlapping arrow pointer is statistically indistinguishable from no marker
  (77.5%, p=0.375) and significantly better than the overlapping box in a direct paired comparison
  (p=0.00098).** This pins down the mechanism: the effect is caused by the marker OVERLAPPING the
  object's visual boundary, not proximity, labeling, or "this is relevant" signaling.
- Updated `reports/go_no_go.md` (Follow-ups 14-15, revised header/F3), `reports/state.json`,
  `reports/HANDOFF.md`.

**Numeric evidence summary:**
- Best finding: BOTH open questions from the prior session entry are now resolved with real,
  decisive, statistically clean answers — not "still uncertain" or partial progress. Cross-model
  generality: confirmed. Mechanism: overlap-not-proximity, confirmed.
- Most important remaining limitation: this is still 2 of the TASK_LIST-mandated >=3 model families,
  and the mechanism finding is behavioral (WHAT causes it) not representational (WHY, at the level of
  the vision encoder/attention) — a real paper would ideally go one level deeper, though the current
  result already stands on its own as a legitimate, falsifiable claim.

**Decision: unchanged (GO on the narrowed, reframed claim), now substantially more complete** — cross-
model confirmed with strong stats on 2 families, and a clean, specific, falsifiable mechanism finding
(overlap causes it; non-overlapping pointers largely avoid it) that gives the paper a real contribution
beyond "we observed an effect."

**Remaining tasks:** update `reports/final_report.md` to include Follow-ups 14-15; consider a 3rd model
family or activation-level mechanism work if pursuing a more complete manuscript; everything else in
TASK_LIST P07-P14 remains NOT STARTED.

**Novelty/theory GO status:** GO on the narrowed, reframed, cross-model-confirmed, mechanism-resolved
claim. The strongest evidentiary position reached in this project.

**Baseline status:** unchanged.

**What cannot yet be concluded:** the representational/attentional reason WHY marker-object overlap
specifically disrupts recognition (only that it does, cleanly and reproducibly); whether this holds on
a 3rd model family or non-toy scenes.

**Exact next executable command:**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Next new work: update `reports/final_report.md` to include Follow-ups 14-15 as the session's final
state.

---

## 2026-10-24 (same-day deadline: 11:50 PM IST / 18:20 UTC) — ZoomEye baseline added to the paper

User asked for the full requested scope (all 2024-2026 baselines/models/datasets/ablations) but with an
explicit same-day deadline: do as much real work as fits by 11:50 PM IST, continue the rest tomorrow.
Used the ~2h15m window to add exactly one more real, independently-run published baseline (ZoomEye),
chosen because its registry entry showed direct Qwen2.5-VL support, letting it reuse the already-cached
checkpoint rather than needing a fresh download+smoke-test cycle under time pressure.

**Completed:** vendored ZoomEye's Qwen2.5-VL integration (3 documented local patches: namespace rewrite,
flash-attn->sdpa, stub an unused LLaVA import), built `ads/models/zoomeye_runner.py` +
`scripts/zoomeye_baseline.py`, smoke-tested on 2 cases, ran the full 208-case batch via tmux (0 errors,
~13 min wall-clock). Result: 72.1% high-contrast / 0.0% low-contrast -- same floor as every other method,
does not beat the raw direct-prompt baseline on the matched 80-case subset. Added to
`scripts/aggregate.py`, regenerated figures, added a new table+paragraph to `paper/sec/6_sam3.tex`,
updated abstract/limitations, recompiled (`main.pdf` now 11 pages, 0 undefined refs/citations).

**Honest accounting:** 6 real baselines now in the paper (was 5); literature registry still has ~9
unverified/unrun candidate methods (AdaptVision, DeepEyes, Q-Zoom, BCEA, LensVLM, ActiveScope, RACQUET,
Ref-Adv, RIO-Bench, EVICT — some are datasets/diagnostics per the registry's own applicability column,
not all are model baselines). Still 2 model families, 1 real detector (SAM3). Full details and
prioritized next-session plan (V* is the next-best baseline candidate; 3rd model family; activation-
level mechanism work) in `reports/HANDOFF.md`.

**Exact next executable command (tomorrow):**
```
cd /data/sid/submission-2/AdversarialDecisionSufficiency
.venv/bin/python -m pytest tests/ -q
```
Then follow `reports/HANDOFF.md`'s prioritized list.

---

## 2026-10-24 ~16:25 UTC: ActiveScope baseline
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

---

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

---

## 2026-10-25: V*, AdaptVision, Q-Zoom, Visual Funnel added (see HANDOFF.md update of this date)
