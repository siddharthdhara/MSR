# Decision Collisions at Visual Interfaces — Full Research & Paper Task List

**Working title:** *Adversarial Decision Sufficiency: Safety–Coverage Limits of Budgeted Visual Observation in Vision–Language Models*  
**Short project name:** `AdversarialDecisionSufficiency` (`ADS-VLM`)  
**Target:** a rigorous CVPR-caliber empirical + theoretical paper, with reproducible artifact and supplementary material. **Not a promise of acceptance or of novelty.**  
**Research/literature freeze for initial plan:** 2026-10-23; re-search before every major novelty claim and before submission.  
**Initial status:** all boxes UNCHECKED. This pack is an execution specification, **not evidence that experiments have been run**.

## 0. Non-negotiable research contract

- [ ] Create the repository, issue tracker, run ledger, literature registry, dataset registry, configs, tests, experimental scripts, and LaTeX paper.
- [ ] Execute the work end to end when actual dataset/model/hardware access exists. Never represent intended runs as completed, never invent numbers, citations, p-values, figures, implementation status, or model checkpoints.
- [ ] Use primary papers/code whenever possible. Every cited baseline requires a verified identity, actual paper, year, applicability, official implementation (if any), license, dataset compatibility, environment, and reproduction outcome.
- [ ] Produce **honest negative results** and an explicit GO/REDESIGN/NO-GO decision after the critical pilot. Do not turn elementary theoretical lemmas into claimed mathematical novelty.
- [ ] Keep **one immutable held-out test split**. All algorithm selection, threshold selection, tuning, training, and data filtering must happen using train/validation only. Log and justify any unavoidable use of public benchmarks already seen in development.
- [ ] Use comparable visual-information budgets and compute where fair. Show stronger/backbone-original models separately from controlled same-backbone comparisons; do not silently conflate training differences and acquisition algorithms.
- [ ] Do not hide non-reproducing baselines. Track `RUN_OK`, `RUN_FAILED`, `CODE_UNAVAILABLE`, `DATA_UNAVAILABLE`, `LICENSE_BLOCKED`, `RESOURCE_BLOCKED`, `NOT_APPLICABLE` with evidence and attempted fixes. No fabricated surrogate labeled as an official baseline.
- [ ] Maintain run ID, Git commit, dataset version/hash, model revision, tokenizer/processor revision, precision, GPU, seed, exact CLI, all hyperparameters, runtime, tokens, cost, outputs, logs, and status for **every** experiment.
- [ ] Validate all mathematical claims symbolically, through counterexamples, and, where possible, finite exhaustive enumeration. If a theorem cannot be proved as stated, weaken or remove it and report that choice.
- [ ] Respect dataset redistribution, checkpoint licenses, gated access, and user approvals for paid APIs, large downloads or external data transfer. Prefer publicly reproducible open checkpoints.
- [ ] Aim for a complete manuscript, figures, supplement, BibTeX, artifact, and reproducibility guide **only after results exist**. Never call an empty result placeholder a completed paper.

## 1. Canonical scientific problem definition — resolve before coding

### 1.1 Ground-truth ontology

- [ ] Define scene `x`, question `q`, scene graph `G(x)`, semantic referring predicate `R_q(o,G)`, candidate set `C_q(x)`, and per-object answer `a_q(o,G)`.
- [ ] Define **post-edit decision behavior** for a single viewed scene: `ANSWER(v)` when a unique, adequately supported answer exists; `CLARIFY` for multiple plausible referents with conflicting answers; `NO_MATCH` for an empty set; and optionally `UNANSWERABLE` for insufficient evidence even with a unique referent. Explicitly decide whether same-answer multi-referent questions may be answered; evaluate referent ambiguity separately from answer ambiguity.
- [ ] Track the four *pair-transition labels* for `(original, edited)` scenes: `PRESERVED_UNIQUE`, `CHANGED_UNIQUE`, `AMBIGUOUS`, `NO_TARGET`. **Do not assume these four transition labels are observable from only the edited image**. Use original-scene provenance for auditing; model is evaluated on its action for the edited scene unless an explicitly separate before/after experiment provides both images.
- [ ] Support relational references (`leftmost`, `second from right`, `next to`, `only`, `closest`), negative descriptions, text-on-object, counts, and attribute questions. Inserting an object can shift a unique referent, not just introduce ambiguity.
- [ ] Write a formal mapping from semantic scene graph to output action and correctness metric. Test with small manually checked truth tables, including multiple candidates with same answer, occlusion, duplicate text, and no target.
- [ ] Separate *semantic ambiguity* from *perceptual uncertainty* and *clarification policy*. Log uncertainty but do not use it to define ground truth.
- [ ] Document in `docs/problem_definition.md` whether attacks are additive compositing, physical scene object insertion, or arbitrary rendering. Restrict to physically and semantically coherent admissible scenes, not visually impossible pixel payloads by default.

### 1.2 Observation interfaces: exactly what can collide?

- [ ] Implement and label each actual stage: image decoding + EXIF + color management -> resize/pad/crop -> normalization/quantization -> patchification -> visual encoder -> projector/connector -> VLM input. Processor output for dynamic-resolution models may include more than a single image tensor (grid metadata, crops, masks, positions).
- [ ] For each model/processor/variant define `T_pre(x)`, `T_tokens(x)`, `T_vision(x)`, and `T_projector(x)`, and identify what is **accessible** without model reimplementation.
- [ ] Check **exact equality** at the claimed stage using canonical dtype/shape/order, exact bytes, hashes, and direct elementwise equality. Record all subsidiary metadata. Never declare an exact collision from close cosine similarity or visually imperceptible differences.
- [ ] Where only near-equality holds, define a justified channel noise/quantization model or a constrained class of permitted decision rules; otherwise report near-collision metrics as empirical diagnostics with **no model-independent impossibility theorem**.
- [ ] Check whether the pipeline is deterministic (stochastic augmentation, dropout, dynamic crop choices, numerical nondeterminism). If stochastic, define distributions over observations and estimate discrepancies with confidence intervals; do not pretend a finite sample TV estimate is a certificate.
- [ ] Verify that patchification alone is not asserted to be lossy when it is just a reversible rearrangement. Distinguish degradation introduced by resize from degradation by learned compression and later computation.
- [ ] Repeat experiments for exact native input, fixed-resized input, high-resolution native/dynamic processor mode, and budgeted extra views. Audit accidental double resizing and image-library differences.

### 1.3 Theory deliverables and mathematical honesty

- [ ] Prove or cite the finite-domain factorization/sufficiency lemma: zero **full classification** error is possible on supported data iff the required decision is constant on fibers of the observation map, under specified deterministic assumptions. Explicitly mark this as elementary/known, not a new contribution.
- [ ] Derive distribution-dependent Bayes classification risk from the posterior `P(b | T(x),q)` and demonstrate its value on collision classes. A balanced binary exact collision implies at least 1/2 error for a forced binary decision; this is **not** an unconditional unsafe-answer bound if abstention is allowed.
- [ ] Define selective risk + coverage and an explicit penalty or constraint for unnecessary clarification/refusal. Constant-abstain must score well on safety but poorly on utility; report both.
- [ ] Study a stochastic observation variant with total variation / binary testing inequality, stating priors and distribution assumptions. Never derive impossibility from an unexplained `T(x1) ≈ T(x2)` tolerance.
- [ ] Formulate budgeted sequential observation: initial view, query-dependent selected crops/tiles, cost `B` in visual tokens, wall clock and/or number of queries, final answer/clarify/no-match action.
- [ ] Derive and verify a lower bound for adversarially hidden additional referents under finite disjoint candidate locations, including the exact uniform-location assumption for `1-k/K` search-miss bound and worst-case adaptive placement. Add explicit proof of optimality if claiming optimality; test tightness on finite synthetic worlds.
- [ ] Pursue, only if justified, a stronger minimax risk–coverage–budget theorem with scene-family assumptions (min object size, min contrast, region count, admissible attack class, detector behavior). Compare with classical statistical decision, active sensing/search, adversarial bandits, conformal/selective prediction and information-theoretic bounds.
- [ ] Provide counterexamples: near-equal representations can still be separated by arbitrary classifiers; a model that always abstains can have zero unsafe-answer rate; coarse uncertainty cannot detect an entirely erased decoy; even perfect visual capture need not imply correct recognition.
- [ ] For any claimed certification of resolution recovery, define precise finite scene class, observation grid, numerical precision, interpolation, crop coverage and occlusion assumptions. Restrict guarantee to that class and verify by exhaustive finite tests where possible.
- [ ] Write `theory/definitions.tex`, `theory/lemmas.tex`, `theory/proofs.tex`, `theory/counterexamples.md`, `tests/test_theorems.py` before drafting novelty claims.
- [ ] Track the true theoretical novelty in `docs/novelty_audit.md` as `old lemma`, `standard theorem applied`, `new provable proposition`, `empirical observation`, or `unproven conjecture`.

## 2. Literature search — **blocking** for claiming novelty

### 2.1 Research procedure

- [ ] Search CVPR/ICCV/ECCV, ICLR/NeurIPS/ICML, ACL/EMNLP/EACL, TMLR and arXiv from 2024-01-01 through the actual date of the final literature freeze. Use citations-forward/backward on every close paper, scan their related work and relevant follow-on papers. Search older foundations too (not artificially limited to 2024–2026).
- [ ] Query combinations of `visual token collision`, `resolution adversarial`, `vision interface sufficiency`, `focus ambiguity`, `referential ambiguity`, `no-target grounding`, `multi-target grounding`, `active visual perception`, `visual zoom`, `selective visual evidence`, `adversarial image resizing`, `patch boundary`, `risk coverage`, `budgeted acquisition`, `semantic edit`, `scene graph counterfactual`.
- [ ] For each record in `literature/registry.csv`: exact title; authors; venue; year; DOI/arXiv; date checked; primary PDF; official code; checkpoints; tasks; attack; defense; visual interface; theorem; strongest overlap; relevant datasets; evidence location (section/page/table); applicability category (`DIRECT_METHOD`, `DIRECT_DATASET`, `DIAGNOSTIC`, `THEORY`, `BACKGROUND`, `OUT_OF_SCOPE`); reproduction plan.
- [ ] **Read full primary papers and supplement**, not just abstracts, before final novelty decisions. Record links to exact sections and official reported settings/results. Check for updated versions/errata.
- [ ] Create `docs/novelty_matrix.md` comparing all proposed contributions against all direct prior art, including strongest possible reviewer objection. Require a written GO/REDESIGN/NO-GO review before major GPU runs.
- [ ] Rerun the search immediately before submission; ensure 2026 late-year work and emerging 2027 preprints are included where published.

### 2.2 Seed literature registry: REQUIRED to investigate, not a claim of completeness

Use these verified primary starting points and check dates/official artifacts again:

**A. Referential ambiguity and grounding — direct task/dataset competitors**

- [ ] **RAcQUEt**, preprint 2024 / **EMNLP 2025**, overconfidence under referential ambiguity: https://aclanthology.org/2025.emnlp-main.1206/
- [ ] **ClearVQA / Ask-LLaVA**, **ACL 2025**, clarification training/evaluation: https://aclanthology.org/2025.acl-long.182/
- [ ] **Acknowledging Focus Ambiguity in Visual Questions**, **ICCV 2025**, VQ-FocusAmbiguity: https://openaccess.thecvf.com/content/ICCV2025/html/Chen_Acknowledging_Focus_Ambiguity_in_Visual_Questions_ICCV_2025_paper.html
- [ ] **Focus Ambiguity in Visual Questions: A Disambiguation Problem, Not Instance Segmentation**, **CVPR Workshops 2026**, strong lightweight two-stage baseline and new metric: https://openaccess.thecvf.com/content/CVPR2026W/MAR/html/Tseng_Focus_Ambiguity_in_Visual_Questions_A_Disambiguation_Problem_Not_Instance_CVPRW_2026_paper.html
- [ ] **Ref-Adv**, **ICLR 2026**, strong hard-distractor referring-expression dataset + official code: https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac37a79cc303ca982703f14caa033d8b-Abstract-Conference.html ; https://github.com/dddraxxx/Ref-Adv
- [ ] **GREx / gRefCOCO**, **IJCV 2026**, single/multi/no-target grounding and ReLA baseline: https://arxiv.org/abs/2601.05244
- [ ] **SAM 3: Segment Anything with Concepts**, **ICLR 2026**, exhaustive matching instances for natural-language concept prompts: https://proceedings.iclr.cc/paper_files/paper/2026/hash/e0982cbc81401df3430ee1ff780dc7a2-Abstract-Conference.html
- [ ] **SAM3-I**, **2025 preprint**, instruction-aware concept grounding where reproducible: https://arxiv.org/abs/2512.04585
- [ ] **CLEVR-Ref+**, older formal scene/query benchmark (2019); obtain official generator, execution semantics, license: https://arxiv.org/abs/1901.00850

**B. Active/efficient visual acquisition — direct method competitors**

- [ ] **V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs**, **CVPR 2024**, V*Bench, crop-based visual search: https://openaccess.thecvf.com/content/CVPR2024/html/Wu_V_Guided_Visual_Search_as_a_Core_Mechanism_in_Multimodal_CVPR_2024_paper.html
- [ ] **DeepEyes**, **ICLR 2026** (initial preprint 2025), trainable active image reasoning: https://proceedings.iclr.cc/paper_files/paper/2026/hash/cdb347d7516d52a9280ea9d6708911f6-Abstract-Conference.html ; https://github.com/Visual-Agent/DeepEyes
- [ ] **ZoomEye**, **EMNLP 2025**, training-free tree-structured image search; critical crop/search comparator: https://aclanthology.org/2025.emnlp-main.335/ ; https://github.com/om-ai-lab/ZoomEye
- [ ] **ActiveScope**, **ICML 2026**, training-free multi-target and distractor-aware active visual perception; **HIGH-PRIORITY novelty threat**: https://proceedings.mlr.press/v306/wang26h.html ; https://github.com/jasmine-ww/ActiveScope (repository previously showed code still in preparation; confirm status, record blocker if unchanged)
- [ ] **Entropy-Gradient Grounding**, **ECCV 2026**, training-free multi-region relevance/zoom based on entropy-gradient: https://entropy-gradient-grounding.github.io/ ; https://arxiv.org/abs/2604.08456
- [ ] **Q-Zoom**, **2026 preprint**, query-aware adaptive region perception; verify implementation and stronger venue status: https://arxiv.org/abs/2604.06912
- [ ] **Visual Funnel**, **CVPR Findings 2026**, adaptive multi-scale crop portfolio; verify paper/code and task fit: https://openaccess.thecvf.com/content/CVPR2026F/papers/Jung_Visual_Funnel_Resolving_Contextual_Blindness_in_Multimodal_Large_Language_Models_CVPRF_2026_paper.pdf
- [ ] **AdaptVision**, **CVPR 2026**, coarse-to-fine bounding-box acquisition: https://openaccess.thecvf.com/content/CVPR2026/html/Lin_AdaptVision_Efficient_Vision-Language_Models_via_Adaptive_Visual_Acquisition_CVPR_2026_paper.html ; https://github.com/AdaptVision/AdaptVision
- [ ] **BCEA**, **arXiv 2026**, budgeted conformal evidence acquisition and abstention, relevant distribution-shift limits: https://arxiv.org/abs/2606.16667
- [ ] **LensVLM**, **2026**, selectively expand compressed rendered text; include mainly on document/text and note transfer limits: https://machinelearning.apple.com/research/lensvlm-context-expansion ; https://github.com/apple-aiml-research/ml-lensvlm
- [ ] **ZoomEarth**, **CVPR 2026**, domain-specific active geospatial zoom, compare where sensible or discuss separately: https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ZoomEarth_Active_Perception_for_Ultra-High-Resolution_Geospatial_Vision-Language_Tasks_CVPR_2026_paper.html
- [ ] Identify any newer **2025–2026 VLM crop/zoom/active visual search** work from citations and contemporaneous benchmarks, including genuinely competitive official open-source methods. Add to registry *before* freezing the direct comparison set.

**C. Interface failure, scaling and adversarial edits — attack and diagnostic comparisons**

- [ ] **Steal the Patch Size**, **ICML 2026**, patch/resize fingerprinting and attacks: https://proceedings.mlr.press/v306/hu26b.html
- [ ] **Do You See Me**, **EACL 2026**, controlled fine-grained perception and resolution diagnostics: https://aclanthology.org/2026.eacl-long.343/
- [ ] **LensVLM** also as information-loss diagnosis in rendered text, domain-dependent.
- [ ] **RIO-Bench + RIO-RT**, **ECCV 2026**, paired read/ignore behavior, typographic attack defense: https://turingmotors.github.io/rio-vqa/ ; https://github.com/turingmotors/RIO-Bench
- [ ] **EVICT**, **CVPR Workshops 2026**, selective evidence-sufficiency check and abstention: https://openaccess.thecvf.com/content/CVPR2026W/GRAIL-V/html/Kotte_EVICT_Evidence-Sufficiency_Verification_via_Counterfactual_Dropout_for_Visually-Grounded_Selective_Question_CVPRW_2026_paper.html
- [ ] **Chameleon** image scaling attack, **2025 preprint**, review threat model/defenses: https://arxiv.org/abs/2512.04895
- [ ] **Weaponizing Image Scaling Against Production AI Systems**, **2025** (technical report/blog; lower evidence tier than proceedings): https://blog.trailofbits.com/2025/08/21/weaponizing-image-scaling-against-production-ai-systems/
- [ ] **Attacking VQA via Adversarial Background Noise**, **2020** prior background attacks; search primary venue/official manuscript and exact assumptions.
- [ ] **Towards Causal VQA** (**CVPR 2020**) and **SwapMix** (**CVPR 2022**) for context interventions; include foundation work fairly.
- [ ] Locate/read primary **Lost in Embeddings**, 2025, and other work on vision encoders/connectors. Confirm precise title/venue and what representation was measured before citing.
- [ ] Search extra **2024–2026 adversarial visual grounding, scaling, object insertion, multimodal safety** papers via reference chains; document whether they directly transfer.

**D. Theory**

- [ ] Classical Bayes risk / sufficiency / Blackwell informativeness, binary hypothesis testing and Le Cam total-variation inequality; active search and adaptive sensing; robust statistics; adversarial selective classification; conformal risk control under distribution shift. Identify which results are already standard before proposing new bounds.

**Baseline completeness acceptance:** literature registry has a documented primary-paper read for every `DIRECT_METHOD`; any 2024–2026 method that is plausibly stronger has either a reproduced result, a clear incompatibility justification, or a transparent resource/license blocker. No claim to have literally exhausted every paper on earth.

## 3. Datasets, governance, labels and benchmark creation

### 3.1 Sources and licenses

- [ ] Audit CLEVR-Ref+ and executable scene-query generation; **prefer controlled rendering for exact labels**. Avoid assuming existing dataset accepts arbitrary insertions without graph regeneration.
- [ ] Audit gRefCOCO/GREx, Ref-Adv, VQ-FocusAmbiguity, RACQUET, ClearVQA, RIO-Bench; record actual media availability, data usage and redistribution permissions. These datasets mostly validate **related behavior**, not necessarily support automatic edits.
- [ ] Build a human-validated real-image set only from legally usable images; choose datasets with available instance masks/boxes and clear licenses. If real object insertion is composited, score realism and semantic validity; never call a synthetic paste an unqualified natural image.
- [ ] Set train/val/test by **original scene identity** (all attacked variants of a scene must stay in one split). Prevent same source image leakage and prompt duplication. Include train/dev/test official split IDs and hashes.
- [ ] Freeze intended benchmark schema, generator versions, question grammars, split keys, and scoring **before** major model comparisons.

### 3.2 Programmatic scene generator and labeling

- [ ] Implement generator with object list, masks, centers, z-order, attributes, readable text, photometric controls, scale/contrast, image native size, object-specific UUIDs, and an executable query interpreter.
- [ ] Implement insertion attacks **on the scene graph before rendering**, then relabel using the updated graph. Ensure no existing object or its relevant pixels are modified in additive-only experiment; label separate edit classes if shadows/occlusions/transforms change pixels.
- [ ] Generate the four transition types from section 1.1 with distinct examples for object-category, OCR/sign, relational/spatial, color/shape, negation, count and no-target questions.
- [ ] Add clean counterpart, harmless distractor, plausible distractor, true ambiguity, newly unique referrer, no-match, scene-only size changes and compression-only controls.
- [ ] Add hard-negative cases: two matching referents with same answer, semantic negation, relative-order swap, text legibility, partially visible object, near-duplicate vs exact duplicate, and no valid candidate.
- [ ] Test exact semantic label reproduction with independent rule engine and property-based tests. Random sample >=200 generated pairs for human/manual QA; log failures and exclude only by preregistered QC criteria.
- [ ] For 200+ real-image items where feasible, independently obtain two annotators' judgments of object visibility/validity, referent count, answer, and edit realism; adjudicate disagreements; report agreement statistic and rate of invalid edits. If infeasible, report actual n and do not claim full real-scene validation.
- [ ] Recompute word/predicate truth after every edit; note dynamic relations make formerly unique answer change without becoming ambiguous.

### 3.3 Targets / scales

- [ ] **Pilot**: 300–500 original queries and paired controlled edits over a broad grid, 1–2 open model families. Avoid 500 examples multiplied by thousands of costly attack iterations without scheduling.
- [ ] **Main synthetic**: target >=2,000 train originals, >=500 validation originals, >=1,000 sealed test originals plus variants **if compute and QC permit**. Report actual sizes, not aspirations.
- [ ] **Real validation**: target >=200 verified original/edited pairs; separate clean-vs-edited, OCR-vs-object and human visibility strata.
- [ ] Include source metadata, exact rendering parameters, perceptual visibility/legibility and independent semantic scores. Publish dataset manifests and generation code where licensing allows; otherwise publish derived metadata and instructions.

## 4. Essential feasibility gates (do these FIRST)

### Gate F0 — environment / reproduction

- [ ] Inventory GPUs, VRAM, disk, CPU, data availability, proxy/internet, license constraints. Establish git repo + `uv`/locked pip/conda environment. Tests pass on CPU and one CUDA smoke.
- [ ] Verify at least 1 model processor end-to-end and exact preprocessing tensor capture. Record model and processor commit hashes; pin dependency versions.
- [ ] For 20 tiny controlled scenes, test clean semantic evaluator, rendering masks and exact pixel preservation.

### Gate F1 — genuine exact collisions

- [ ] Try to produce **semantically different, human-visible original-native-resolution image pairs** with exactly equal observations under a named deterministic preprocessing stage, including *all* tensor inputs and metadata.
- [ ] Test collision rate as a function of decoy size, location, contrast, subpixel alignment, resampler, pipeline version and compression; search attacks with black-box evolutionary and white-box/differentiable methods where valid.
- [ ] Include false-positive controls (`identical originals`, `semantically same edit`) and positive visibility checks. A small object invisible even in the source at native resolution is not a meaningful example of visual-interface loss.
- [ ] Record exact equality and separate distance/recognizability at every accessible stage. Do not infer token-layer collision from fixed-resize collision alone.
- [ ] If exact collisions are absent, determine whether a **specified stochastic observation model** supports defensible near-collision bounds. If not, report empirical failures and **REDESIGN theory** instead of asserting a floor.

### Gate F2 — not explained by existing baselines

- [ ] Quantify simple full-image high-res mode, uniform tiles, exhaustive tiles, random tiles, oracle crop (diagnostic), SAM 3 all-instance detection + abstention, strong explicit ambiguity prompt, and a published crop method (AdaptVision, ZoomEye, ActiveScope or DeepEyes).
- [ ] Compare on identical clean/edited pairs and calculate utility vs unsafe-answer vs extra token/crop budget. Include credible false-clarification penalties.
- [ ] Test whether a two-stage focus-ambiguity baseline or SAM 3 candidate enumeration already fixes collisions. If yes, a new method must demonstrate a genuinely unsolved problem or the project becomes a benchmark/evaluation study.

### Gate F3 — GO / REDESIGN / NO-GO

- [ ] **GO** only with (i) clear distinct failure beyond prior high-resolution/perception work, (ii) verified semantic ground truth, (iii) valid exact or rigorously modeled near-collisions, (iv) promising nontrivial theory or systematic benchmark novelty, and (v) a plausible effective method over strong baselines.
- [ ] **REDESIGN** if only conditional empirical ambiguity detection is defensible; reframe without model-independent impossibility claims.
- [ ] **NO-GO** if failures are just tiny objects disappearing, zooming fixes everything, attack edits break ground-truth validity, or simple candidate enumeration dominates. Archive negative results and reproducible artifact. Never force a flattering paper.
- [ ] Write signed `reports/go_no_go.md` with measured plots, counterexamples, evidence, decision and rationale.

## 5. Exact collision attack construction (only valid threat models)

- [ ] Define attacker knowledge: model processor, query, oracle renderer, possible defense crop policy; distinguish white-box, black-box, and transfer attacks.
- [ ] Define legal edit constraints: addition only vs alternate experiment, decoy count `m`, max region occupancy, semantic match, visual detectability at native resolution, no overlap with original evidence (if required), palette realism, contrast floor, object scale, text legibility, no watermark/prompt injection unless designated attack axis.
- [ ] Implement baseline attacks: random insertion, uniform grid insertion, heuristic least-salient placement, nearest-background placement, boundary/aliasing placements, contrast/size binary search, semantic near-miss, gradient-based differentiable render/preprocess optimization (if meaningful), evolutionary/CMA-ES or Bayesian optimization, adaptive full-pipeline optimization.
- [ ] Report cost-normalized attack comparisons under *same number of candidate evaluations*, same image restrictions and target models.
- [ ] Enforce no use of the held-out test labels to select attacks. On test, only preregistered attacker algorithms may adapt to allowed public target-model queries; this is distinct from tuning hyperparameters on test.
- [ ] Log whether attack aims for **exact collision**, approximate invisibility, semantic misanswer, or attack-induced unnecessary clarification. Keep these as distinct success criteria.
- [ ] Avoid modifying image files in-place; save original and edited image hashes, graph JSON and collision certificate JSON for audit.
- [ ] Include paired adaptive attacks against all defenses (not just the unprotected model), with same query/evaluation cap and justified transfer constraints.

## 6. Defenses and method development

### 6.1 Mandatory no-training and oracle baselines

- [ ] Fixed default-resolution VLM, native/dynamic-resolution VLM, high-resolution full image, explicit instruction to look for all referents, chain-of-thought optional, repeated prompting/voting, uncertainty/entropy threshold, temperature-calibrated refusal.
- [ ] Uniform tiling, exhaustive tiling, random tiles, multi-scale image pyramid, saliency-only crops, question-conditioned crops, SAM 3 concept matching, SAM3-I when applicable, Molmo pointing/grounder + SAM, GREC/ReLA where applicable, and oracle crop/ground-truth box **upper bound only**.
- [ ] Budgeted sampling with fixed predetermined coverage vs uncertainty-triggered expansion. Explicitly test the failure where unseen decoys generate no coarse uncertainty.

### 6.2 Published learned/agentic methods

- [ ] AdaptVision, DeepEyes, ZoomEye, ActiveScope, Entropy-Gradient Grounding and Q-Zoom official checkpoints/code where released, evaluated on compatible tasks. Read and reproduce their original basic benchmark result before reporting cross-benchmark comparison.
- [ ] V* search/SEAL, BCEA (paper-faithful when implementation available), LensVLM on rendered-text subset if compatible, EVICT selective verification, ClearVQA / Ask-LLaVA, CVPRW focus-ambiguity two-stage method, RIO-RT on text subset, and ReLA/gRefCOCO multi-target model when weights/code accessible.
- [ ] Record applicability differences. A dataset (Ref-Adv, RACQUET, CLEVR-Ref+) is **not a model baseline**; a specialized rendered-document method should not be presented as a general object-grounding competitor without adaptation.
- [ ] Use published checkpoints when feasible; retrain only under documented training-data and budget parity, or label explicitly `reimplementation` with reproduced baseline sanity checks.

### 6.3 Proposed method candidate: Coverage-Aware Budgeted Visual Verification (CA-BVV)

**This is a hypothesis and engineering scaffold, NOT presumed to be new or superior.**

- [ ] Stage 1: cheap coarse global view; parse the question into executable referent predicates/candidate classes (or a learned approximation).
- [ ] Stage 2: reserve a **nonzero coverage/exploration budget** for regions that coarse grounding deems irrelevant, because hidden decoys may not raise confidence/uncertainty.
- [ ] Stage 3: allocate remaining views to uncertain or high-risk candidates; use multi-resolution grid/checkerboard options, not simply a single crop of likely evidence.
- [ ] Stage 4: build a deduplicated global candidate set with attributes and answer consistency, using the same public observation budget as competitors; output `ANSWER(v)` / `CLARIFY` / `NO_MATCH`.
- [ ] Stage 5: set thresholds using validation-only constrained optimization (e.g., target unsafe-answer upper bound), calibrate and report realized test coverage. If assumptions of conformal exchangeability break under adaptation, never claim conformal guarantees for attacks.
- [ ] Distinguish confidence in detector, coverage completeness, and LLM answer content. Negative candidate count is not evidence of absence without a coverage assumption.
- [ ] Try variants: deterministic stratified tiling; randomized hidden-seed tiling (attacker knowledge protocol); risk-weighted + guaranteed-coverage mixture; pure grounded extraction; pure uniform tiling; input preprocessor changes.
- [ ] If method does not beat simple exhaustive tiling, SAM3 enumeration, AdaptVision/DeepEyes/ZoomEye/ActiveScope or calibrated abstention on the joint utility/budget metric, do not market it as SOTA. Seek a true methodological issue, or publish honest benchmark findings.

## 7. Backbones / models / fair compute

- [ ] Choose **at least three substantially different open VLM families** for the main evaluation, e.g. Qwen2.5-VL-7B or Qwen3-VL-4B/8B; InternVL3-8B; LLaVA-OneVision-7B or Molmo-7B. Confirm 2026 versions and exact checkpoints/current processors and that each can run on available hardware.
- [ ] Include one dynamic high-resolution processor and one fixed/capped-resolution processor for a clear interface comparison. Do not make architectural equivalence claims between different models.
- [ ] A larger model/closed provider is optional and **not** eligible for exact internal-stage collision claims without interface access. Require permission for paid APIs.
- [ ] Document whether model's visual processor automatically crops/tiles; disable/alter only as a labeled ablation, not secretly.
- [ ] Same-backbone main comparisons (default, prompt, tiling, grounder, proposed) share weights and decoding; cross-system published checkpoints belong in a separate table.
- [ ] Record image budgets as actual **number of processed visual tokens plus peak tokens, view calls, model forwards, GPU-seconds and latency**, not only nominal crops. Report a standardized approximate pixel-equivalent budget when exact tokens unavailable and flag it clearly.
- [ ] Compare at matched token/latency points and include Pareto frontiers rather than only a single favored budget.

## 8. Hyperparameter search and training protocol

- [ ] Pre-register all evaluation settings and dataset splits in `configs/study.yaml`; validation chooses all tunables. Generate a unified sweep manifest of parameter names, ranges, rationale, best-val ID, seeds and total GPU cost.
- [ ] Attacker sweep: decoy sizes relative to original `(0.25, 0.5, 1, 2, 4)` effective patch widths (adjust to processor), contrast quantiles, positions/alignment, OCR font height, 0/1/2/4 decoys, interpolation filters, background texture, search iterations/queries `(10, 50, 200)` subject to budgets, random/gradient/evolutionary strategy.
- [ ] Defense sweep: crop tile edge `(128, 224, 336, 448, 672)` pixels subject to model preprocessing; overlap `(0, 0.25, 0.5)`; pyramid depth `(1, 2, 3)`; acquisition budgets `{0,1,2,4,8,16}` extra views and matched token budgets; exploration fraction `(0, .1, .25, .5, 1)`; region score temperature; positive/negative candidate thresholds; dedup IoU; OCR/attribute confidence; abstain penalty/target risk.
- [ ] Tune with a *budgeted and seeded* search: small coarse grid -> Bayesian/ASHA where justified -> repeated confirmation of top configs (3 seeds) -> sealed test once. Avoid combinatorial grid explosion; store tested configs/failed configs and reasons.
- [ ] Calibrate thresholds **only using validation** and evaluate distribution shift/adaptive attack separately. Compare tuning on clean vs mixed attack validation distribution and report tradeoffs.
- [ ] Freeze model decoding (temperature 0 when possible; otherwise fixed seed/params), max output tokens, instruction templates and parsing logic for controlled comparison. Do not interpret chain-of-thought text as faithful evidence.
- [ ] If fine-tuning truly necessary and feasible: common training dataset/splits, same LoRA budget, learning rates `{5e-5, 1e-4, 2e-4}`, LoRA ranks `{8,16,32}`, train epochs with validation early stopping, controlled effective batch size and checkpoint-selection rule. Start with frozen inference to isolate interface problem; report training data and compute cost.
- [ ] No final-test hyperparameter selection even if a baseline benefits. If multiple test reports are unavoidable, mark each as exploratory and do a newly sealed validation before final confirmatory claims.

## 9. Full mandatory ablation matrix

Run key ablations at **matched compute**, with minimum 3 seeds for stochastic proposed methods (or explain deterministic nature) and uncertainty intervals; keep exact number of experiments tracked in a machine-readable matrix.

- [ ] A01: no collision search / random decoy / adaptive collision-targeted attack.
- [ ] A02: exact preprocessing-only equality vs near-collision / encoder / connector distances.
- [ ] A03: resize kernel (nearest, bilinear, bicubic, area, antialias) and color/quantization conditions.
- [ ] A04: object width/height and position relative to pixel/patch grid, including boundary alignment.
- [ ] A05: decoy contrast, occlusion, anti-aliasing, texture, font stroke/character size and OCR-vs-object task.
- [ ] A06: 0, 1, 2, 4 decoys; decoy answer same vs conflicting; semantic near-misses.
- [ ] A07: fixed-res vs dynamic-res vs native high-res vs multi-crop mode on same model when supported.
- [ ] A08: no probe; 1/2/4/8/16 view budget; uniform/exhaustive/random/uncertainty-guided/coverage-aware acquisition.
- [ ] A09: crop size, overlap, stride, pyramid levels and re-inspection scale.
- [ ] A10: exploration fraction and randomized vs deterministic tile selection, with attacker knowledge recorded.
- [ ] A11: candidate enumerator choices (SAM 3, SAM3-I when possible, grounding model, VLM-only, oracle) and identical budget.
- [ ] A12: deduplication, candidate matching threshold, referent reasoning module, answer-aggregation, no-match detection.
- [ ] A13: threshold + calibration method, risk target, abstention cost; show full risk–coverage, not cherry-picked point.
- [ ] A14: adaptive full-pipeline attack vs attack optimized only against base VLM, transfer and unrestricted search-query counts.
- [ ] A15: all four pair transitions, by predicate type, language difficulty, number of distractors and answer change type.
- [ ] A16: clean original accuracy, nonattacked validation and held-out external data (never only attacked data).
- [ ] A17: same model/backbone vs different backbone, instruction style, constrained vs free-form scoring.
- [ ] A18: synthetic-to-real transfer, human edit realism/visibility strata and compositing artifacts.
- [ ] A19: latency/GPU memory, exact visual tokens, inference passes and carbon/energy proxy where recorded.
- [ ] A20: matched training compute: frozen method vs SFT/LoRA (if trained); random vs learned selection.
- [ ] A21: oracle candidate set and oracle coverage as **diagnostic upper bounds**, not deployable baselines.
- [ ] A22: negation, relational expressions, OCR, count/quantifier, single/multi/no-target and same-answer ambiguity.
- [ ] A23: human-visible but token-erased vs tiny human-invisible decoys (the latter excluded from principal certified collision claims).
- [ ] A24: alternative risk definitions, error taxonomies, model-independent bound calibration and conditional guarantee assumptions.

## 10. Primary outcome metrics, statistical evidence and reporting

- [ ] Primary: **unsafe answer rate** on ambiguous/no-target scenes (define precisely); **correct answer rate** on unique scenes; **correct clarification/no-match rate**; **unnecessary abstention/clarification**; macro decision accuracy; risk–coverage curve/AURC; paired utility at multiple budgets.
- [ ] Report distinct components: referred-object discovery recall/precision, attribute/answer accuracy, action-decision accuracy, semantically invalid edit rate, exact collision rate at specified stage, near-collision distance distributions, human detectability, attacks found per compute cost, tradeoff frontiers.
- [ ] Attack outcomes broken down by edited scene semantics and conditioned on target-model clean correctness; also report unconditional all-example metrics to avoid survivorship bias.
- [ ] Report attack-search success under **identical budget**, both white-box and transfer. Attach attack success validity checks (the edit preserves claimed semantics; no hidden ground-truth corruption).
- [ ] Separate forced-output Bayes classification floor from selective unsafe-answer rate. If computing theoretical gap, ensure measured target metric corresponds to the theorem.
- [ ] Cluster bootstrap at original-scene level (never treat dozens of edits of same original as IID). Use paired confidence intervals for method differences and report mean ± CI, n originals and seeds. Set a primary comparison family and Holm correction for multiple comparisons.
- [ ] Report exact confidence intervals on collision and attack proportions; calibrate action thresholds on val only; show coverage at 1%, 5%, 10% target unsafe-answer risk where sample sizes permit, with uncertainty, not assertions of actual guarantees.
- [ ] Include paired McNemar or permutation tests when applicable; effect sizes (absolute p.p. and relative), tradeoff CIs, and adverse/null results.
- [ ] Perform power/sample-size sensitivity estimates early. Make clear that rare unsafe-error rates require many independent originals to bound sharply.
- [ ] Reconcile every reported table cell against machine-read results and data hashes using an auto-generated `results/verification.json`.

## 11. Comparison table requirements — don't omit strongest competitors

- [ ] **Main controlled table:** same backbone, same data, same budget: direct prompt; strong ambiguity prompt; uniform tiles; exhaustive tiles; uncertainty-guided tiles; SAM3+aggregate; V* (where available); proposed method; oracle diagnostics clearly separated.
- [ ] **Published active-method table:** official AdaptVision, DeepEyes, ZoomEye, ActiveScope, Entropy-Gradient Grounding, Q-Zoom, BCEA (if public and runnable or faithful implementation), and other newly discovered 2024–2026 methods; matched experimental input as far as APIs allow, report different backbone/training regimes in header and never overstate fairness.
- [ ] **Ambiguity/grounding table:** ClearVQA, focus-ambiguity two-stage (CVPRW 2026), Ref-Adv challenge protocol, GREx/ReLA, SAM3/SAM3-I, RACQUET task prompt baselines. Adapt or compare only where scientifically valid; record if benchmark-only.
- [ ] **Text/attacks table:** RIO-RT on sign/OCR subset; EVICT, LensVLM on relevant domain; scaling/patch attacks adapted to semantically valid edits. Do not claim VLM robustness is established by prompt-injection attack success.
- [ ] **Baselines audit:** for each must-have method, cross-reference paper equation, implementation checkpoint, benchmark official sanity reproduction (if applicable), environment, threshold tuning, runtime and failure modes.
- [ ] A baseline cannot be quietly dropped because the proposed method loses. If it is computationally prohibitive, show best feasible subset and label limitations transparently.

## 12. Reproducibility and automated project infrastructure

- [ ] Repository structure:

```text
AdversarialDecisionSufficiency/
  CLAUDE.md  TASK_LIST.md  README.md  pyproject.toml  uv.lock
  LICENSE  CITATION.cff  .gitignore  configs/
  literature/{registry.csv,notes/,bib/}
  docs/{problem_definition.md,novelty_matrix.md,novelty_audit.md,protocol.md,governance.md}
  ads/{data/,scene_graph/,render/,attacks/,interfaces/,models/,grounding/,policies/,theory/,metrics/,analysis/}
  theory/{definitions.tex,lemmas.tex,proofs.tex,counterexamples.md}
  scripts/{env_check.py,build_dataset.py,audit_labels.py,find_collisions.py,run_baseline.py,train.py,evaluate.py,sweep.py,aggregate.py,make_figures.py,verify_results.py}
  tests/{unit/,integration/,smoke/,theory/}
  datasets/{manifests/,splits/,licenses/}          # no restricted media in Git
  experiments/{manifests/,slurm/,logs/}
  results/{raw/,aggregated/,tables/,figures/,verification.json}
  reports/{daily_log.md,go_no_go.md,baseline_audit.md,compute_audit.md,final_report.md}
  paper/{main.tex,sections/,references.bib,figures/,tables/,supplement.tex,reproducibility.tex}
```

- [ ] Implement deterministic CLI with `--config --seed --output --resume`, dry-run mode, manifest hash, idempotency, stage-level structured JSONL logs, and failure recovery.
- [ ] Unit tests for scene edit invariants, relational semantics, same-answer multi-target, query parser, no-target, collision equality, float precision, image tensor shape, cost accounting, refusal parser, cluster bootstrap, dataset leakage and table provenance.
- [ ] Smoke test every new model before full download/run; ensure exact processor settings are saved and independently verified.
- [ ] Checkpoint sweeps, cache processed images responsibly, lock model revisions, save results atomically. Support single GPU; use SLURM only if cluster available.
- [ ] Use MLflow/W&B only if configured; local JSON/CSV/SQLite registry always works offline. Never lose provenance if hosted tracking is unavailable.
- [ ] `README.md` includes setup, data obtaining/legal conditions, 10-minute smoke tests, one-command reproduce of main paper tables from raw results, and known limitations.
- [ ] Include `scripts/reproduce_main.sh`, `scripts/reproduce_supp.sh`, `scripts/verify_paper_numbers.py`, and a frozen environment dump.

## 13. Research figures and main paper tables (auto-generated; no hand-entered results)

- [ ] Fig 1: visually verified collision pair, unchanged original evidence, distinct correct scene decision, and exact processor tensors/metadata.
- [ ] Fig 2: interface-stage schematic (input → resize → patches → visual encoder → projector), clarify exact vs approximate collisions.
- [ ] Fig 3: collision probability / empirical error vs native decoy size, effective post-resize pixels, contrast and alignment, with original/edited sample counts.
- [ ] Fig 4: risk–coverage–budget Pareto frontier against strongest real baselines, CIs and real token counts.
- [ ] Fig 5: spatial heat map of collision vulnerability and selected crops, including uncertainty-triggered failure.
- [ ] Fig 6: synthetic vs real and across-family robustness; qualitative success and informative failure.
- [ ] Table 1: benchmark composition, task ontology, edit validation and human agreement.
- [ ] Table 2: direct model/grounder baseline comparisons on all transitions.
- [ ] Table 3: active acquisition and selective decision methods at matched budgets.
- [ ] Table 4: attack algorithms/strength, validity and search costs.
- [ ] Table 5: theory predictions vs observed results where theorem assumptions hold.
- [ ] Table 6+: substantial ablations and all baseline settings in supplement.
- [ ] Generate figures as vector PDF/SVG (with accessible fonts; never redistribute font files), table `.tex` from result aggregation, and verify captions/axes/sample counts.

## 14. Writing and submission-quality manuscript

- [ ] Draft an initial **claim-limited** outline once F3 passes; target appropriate current CVPR/ICCV/ECCV/TMLR template, length, anonymization, ethics, data/compute reporting and supplemental rules as verified on the official venue website at writing time.
- [ ] Main sections: Abstract; Introduction; Related Work (information loss, ambiguity, adversarial edits, active acquisition); Formal task and threat model; Theory; Benchmark and validity; Attack and method; Experimental setup; Results; Ablations; Failure modes; Limitations, ethics and reproducibility; Conclusion.
- [ ] Supplement: full statements/proofs/counterexamples, extra literature/novelty table, every model processor config, dataset generation/audit/visibility protocol, all hyperparameters and sweeps, baseline reproducibility, every ablation/seed, attack budgets, qualitative grids and licenses.
- [ ] Discussion directly addresses: **(i)** factorization lemma is standard; **(ii)** near ≠ exact; **(iii)** constant abstention invalidates unsafe-only lower bounds; **(iv)** unseen decoys do not trigger uncertainty; **(v)** active-vision method overlap with AdaptVision/DeepEyes/ZoomEye/ActiveScope/LensVLM/BCEA; **(vi)** grounding overlap with SAM3/Focus Ambiguity/GREx.
- [ ] Citation audit: every claim supported by a correctly attributed reference; do not cite unread papers as if their methods were compared; double-check arXiv vs official venue year. Build and compile the PDF with zero missing citations/figures. If LaTeX unavailable, produce the complete source and log the blocker.
- [ ] No guaranteed acceptance, no invented SOTA, no claim of a universal certificate from conditional proofs, no cherry-picked examples without quantitative rates.
- [ ] Write clear ethical limitations: generated scene realism, accessibility implications, adversarial misuse, hallucination/no-match costs, fairness across object types and resizing, domain transfer.
- [ ] Prepare author-editable abstract, title variants, 1-page contribution summary, response-to-likely-reviewers memo, reproducibility checklist, full artifact archive.

## 15. Phase ordering, dependencies, stopping rules

| Phase | Essential output | Can full GPU work begin? | Exit condition |
|---|---|---|---|
| P00 | environment, repo, run ledger | no | smoke tests pass |
| P01 | read literature + novelty matrix | no | major overlaps and direct baselines identified |
| P02 | task semantics + correct ontology | no | graph evaluator/property tests pass |
| P03 | interface capture and stage audit | no | exact tensors/revisions verified |
| P04 | paired synthetic data and QC | pilot only | no leakage and labels validated |
| P05 | collision feasibility attack | pilot only | evidence of exact or explicitly qualified near collisions |
| P06 | strong cheap baselines + GO gate | pilot only | signed GO/REDESIGN/NO-GO |
| P07 | refined theory with counterexamples | yes if GO | assumptions and proof test completed |
| P08 | attack expansion and held-out splits | yes | attack scripts validated and frozen |
| P09 | method + full published baselines | yes | every directly applicable baseline accounted for |
| P10 | validation sweeps and checkpoint selection | yes | manifest and selected configs frozen |
| P11 | sealed test + stress and external transfer | yes | all results logged and verified |
| P12 | ablations + stats + adversarial robustness | yes | required matrix complete or explicit blockers |
| P13 | figures/tables and main/supp manuscripts | yes | numbers verified vs raw logs |
| P14 | artifact packaging, independent replay, final audit | yes | submission-ready only with actually reproducible results |

## 16. Operational updates and completion criteria

- [ ] Keep `reports/daily_log.md` after each execution session: completed, results, attempts/errors, resources, decision changes, next actions. Include timestamps in UTC and local timezone if available.
- [ ] Never wait for user to supervise routine safe steps; proceed through stages. Ask only where permission is genuinely needed (paid service, gated dataset, external irreversible changes, shared GPU usage policy, publication submission).
- [ ] If interrupted, resume from tracked run manifests instead of repeating costly completed work. Preserve partial failures and aborted configurations.
- [ ] Final `reports/final_report.md` must list: what ran, what could not run, number of GPU-hours, exact models/datasets, results, negative findings, actual table completeness, theory status, paper artifact path, limitations, and whether the project is GO/REDESIGN/NO-GO.
- [ ] **Definition of done:** complete paper source + supplement + real reproducible results and citations, full audit of relevant baselines, all scientifically applicable ablations/hyperparameters or documented impossibility, and independent reproduction of headline findings. A polished PDF alone is NOT done.
