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
