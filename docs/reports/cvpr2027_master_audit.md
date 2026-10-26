# CVPR 2027 master audit

## Current verdict

The project has substantial verified empirical evidence and a complete routed-method story, but it is not yet scientifically complete for a final CVPR submission because multiplicity correction for the published-method audit and independent annotation verification remain unfinished.

## Highest-priority findings

1. Router numbers are reconcilable: standard ADS-Scale and large-target ADS-Scale are different populations.
2. Scene-grouped calibration/test separation is implemented and tested.
3. The router comparison has fixed, geometry-only, confidence-only, calibrated, paired-uplift, and oracle baselines.
4. The supplementary material now contains router tables, notation, proposition/proof, risk--coverage figure, and exact reproduction commands.
5. Main paper and supplement compile with the official CVPR 2027 v1 style; the three previously overfull formal equations were split and no longer produce overfull-box warnings.
6. Standard ADS-Scale now has a separate grouped five-fold tiny-object routing analysis. Macro results are: NONE 63.85%, text coordinates 70.20%, calibrated 73.59%, paired-uplift 73.59%, and per-scene oracle 79.72%; these are not substituted for the large-target result.
7. Proper held-out baselines now show global/model-only 72.11% and size-only 73.11%, leaving only a modest 0.48-point gap to model-and-size routing. The contribution should be framed as a size-conditioned refinement.

## Blocking items

- Define and regenerate corrected significance families for the 23-method audit.
- Complete primary-source literature verification.
- If human annotation is required, obtain annotators; otherwise report it as blocked/limitation.
- Confirm CVPR 2027 author-kit requirements separately from the current CVPR template.
