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
