# Tiny-router integrity audit

## Source and population

The audit uses the nine files in `results/raw/adsscale/`. Each file contains 6,600 rows: 600 scenes × 11 conditions. All nine models contain scene IDs 0--599 and the complete seven-action set used by the routing policies (`NONE`, `BOX6`, `PAD16`, `PAD32`, `ARROW`, `TEXT_COORD`, and `DUAL_VIEW`) for every scene.

## Grouping and manifests

For every model, `scripts/analyze_tiny_router.py` writes `experiments/manifests/tiny_router_<model>.json`. Each manifest records scene ID, grouped fold, target size, paraphrase ID, row IDs, answer strings, and predicates for every action. Integrity checks reject missing actions, duplicate row IDs, or noncanonical scene IDs.

The fold assignment is `fold=(scene//5)%5`. Every condition for a scene remains in the same fold. The standard ADS-Scale rows contain one paired scene record per condition; related conditions are therefore grouped. Calibration rows are drawn only from the four non-test folds.

## Reproducibility

Run:

```bash
python3 scripts/analyze_tiny_router.py
python3 scripts/validate_research_integrity.py
```

The generated result is `results/aggregated/tiny_router_statistics.json`. Its policy accuracies reproduce the earlier `results/aggregated/tiny_router.json` macro values for the fixed, calibrated, paired-uplift, geometry, and oracle comparisons.

## Findings

No duplicate, missing-action, scene-alignment, or fold-overlap errors were found. The raw rows do not contain token-level confidence scores; confidence-constrained prediction routing is therefore not evaluated as an available method. Confidence in paired uplift is evaluated separately through calibration-only clustered bootstrap lower bounds.
