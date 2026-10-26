# CVPR 2027 submission readiness

## Current status: SUBMISSION-FOCUSED, QUALIFIED

### Strong

- Main phenomenon and failure taxonomy are supported.
- Nine-model and real-image evidence exists.
- Routing method has held-out, cross-fitted, transfer, cost, risk--coverage, and baseline evidence.
- Standard tiny-object routing is now evaluated separately: calibrated and paired-uplift routing reach 73.59% versus 63.85% for NONE; confidence-constrained routing is unavailable because the raw rows contain no confidence field.
- Raw outputs, scripts, tests, tables, figure, notation, and proof are present.
- The manuscript now uses the official CVPR 2027 v1 author kit, has no unresolved `??` placeholders, and contains an LLM Usage Statement.

### Qualifications and remaining checks

- The 23-method audit’s headline significance counts now use Holm correction over a defined family of 22 matched-control comparisons.
- COCO-SmallColor annotation quality is not independently adjudicated.
- Native mark-aware VLM comparison and faithful published adaptive-router
  comparisons are not completed; the paper now reports this explicitly.
- Literature verification is complete for the directly cited overlap papers;
  later literature should still be checked at the final submission cutoff.
- Author confirmation is still needed for the complete LLM tool disclosure, and the formal equations should be visually tightened.
- Official Semantic-SAM Swin-T availability is now verified, but native SoM
  execution is blocked by its legacy `detectron2`/SEEM dependency stack; the
  centre-tag pilot remains non-native.
- Florence-2 coordinate conversion is verified and all-candidate overlays are
  available, but relation-aware detector-to-referent selection is not yet
  validated.

The detailed Phase 6 status is in `docs/reports/cvpr2027_phase6_status.md`.

## Phase 7 decision

The manuscript has been rebuilt with a narrower, evidence-matched title and
abstract: markers **disrupt small-referent answers**. The mechanism language
does not claim literal feature erasure because the colour probe remains
decodable and the smallest target/marker regions are not token-separable.

### Mandatory blockers before upload

1. Author confirmation of the complete LLM Usage Statement, including any
   ChatGPT or other tools used outside the recorded Copilot workflow.
2. Confirm all author metadata, anonymization, OpenReview profiles,
   reviewer-enrollment requirements, and the official submission deadline.
3. Perform the final human visual inspection of every PDF page and confirm
   that all coauthor and funding information is compliant with review mode.

### Scientific qualifications that must remain

- Native SoM-LLaVA evaluation is not claimed; the official checkpoint is
  accessible but its legacy segmentation runtime is incompatible with the
  current environment.
- Florence-2 is a negative localization diagnostic, not detector-assisted
  evidence.
- COCO-SmallColor labels are rule-based and unaudited.
- The ViP-LLaVA 30-scene pilot is not evidence of marker degradation because
  its clean baseline is 3.3%.
- Routing is an empirical mitigation; model-and-size adds only +0.48 pp over
  size-only selection.

### Artifact check

- `paper/main.pdf`: rebuilt, 11 total pages; References/LLM statement begin
  on page 9, leaving eight pages of main content.
- `paper/supplement.pdf`: rebuilt, 18 pages.
- Tests: 35 passed.
- Placeholder and research-integrity checks passed.
