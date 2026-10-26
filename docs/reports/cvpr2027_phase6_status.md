# CVPR 2027 Phase 6 status

Date: 2026-10-26

## Submission assessment

**Additional work is required; the repository is not yet submission-ready.**
The principal marker-induced small-referent result remains supported, and all
regression/integrity checks pass. The newly verified evidence does not justify
upgrading the mark-aware or detector-assisted pilots to headline comparisons.

## Completed in this phase

- Verified the official Semantic-SAM Swin-T release asset is accessible,
  intact, and deserializes successfully.
- Attempted the official Semantic-SAM demo and documented the genuine legacy
  dependency blocker (`detectron2`, plus SoM's separate SEEM/SAM stack).
- Audited V*Bench `[x,y,w,h]` conversion and exact resize scaling.
- Added geometry regression tests and rendered 100 detector diagnostic
  overlays.
- Preserved the expanded 50 V*Bench + 50 TreeBench all-candidate Florence-2
  pilot without answer-based box selection.
- Kept native SoM, relation-aware detector selection, and full mark-aware
  comparisons explicitly gated.

## Required before submission

1. Reproduce one official native SoM image-marking example in a compatible
   environment, then run a small paired SoM-LLaVA positive-control set.
2. Implement and validate task-appropriate detector referent selection, or
   restrict the detector claim to candidate localization diagnostics.
3. Finish primary-source literature verification for unresolved SoM-LLaVA,
   Graph-of-Mark, VP-Bench, and visual-prompt fragility records.
4. Obtain independent COCO-SmallColor adjudication or retain the dataset as a
   clearly limited rule-based auxiliary result.
5. Reconcile all manuscript statements about SAM3/mark-aware evidence with
   the raw records, rebuild both PDFs, and perform the final page/layout
   inspection.

## Optional improvements

- Run the Swin-L checkpoint after the Swin-T pipeline works.
- Add confidence-stratified SAM3 results if authorized access is available.
- Expand randomized colour-probe controls only if they change the mechanism
  claim materially; otherwise retain the current narrowed interpretation.

## Validation

- `python3 -m pytest -q`: 35 passed.
- `scripts/validate_research_integrity.py`: passed.
- `scripts/check_manuscript_placeholders.py`: passed.
- Current artifacts: `paper/main.pdf` (11 total pages) and
  `paper/supplement.pdf` (18 pages). The main-content page-limit and final
  visual inspection remain required submission checks.
