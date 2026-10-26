# Statistical integrity audit

## Router population reconciliation

The apparently contradictory accuracies come from different experiments:

| Evaluation | Scenes/model | Models | Conditions | Size distribution | NONE |
|---|---:|---:|---|---|---:|
| Standard ADS-Scale | 600 | 9 | 11 | sizes 1,2,3,4,6,8; 100 each | model-dependent, macro about 65.6% |
| Large-target ADS-Scale | 600 | 9 | 11 | half-widths 16,32,48,64,80; 120 each | macro 96.52% |
| Held-out calibrated router | 300/model | 9 | same paired actions | odd scenes of large-target run | NONE 96.52%, router 97.93% |
| Five-fold paired-uplift | 600/model | 9 | same paired actions | grouped folds independent of size cycle | NONE 96.65%, router 97.96% |

The 15%--36% values belong to the smallest bins of the standard ADS-Scale run, not to the large-target router population. Raw verification is performed by `scripts/validate_research_integrity.py`; each large-target model has 6,600 rows, 600 scenes, and 120 scenes per target size.

## Leakage

All action rows for a scene are grouped before splitting. Calibration and test scene IDs are disjoint. The paired-uplift five-fold assignment uses `(scene // 5) % 5`, avoiding correlation with the deterministic size cycle. Oracle results are explicitly non-deployable. The integrity script checks duplicate row IDs, required conditions, scene counts, and size denominators.

## Remaining statistical work

The published-method audit now stores exact raw and Holm-adjusted McNemar p-values. The headline family is the 22 matched-control comparisons, excluding the separate forced-search V*/SEAL configuration. The corrected significant improvements are DeepEyes-7B, Entropy-Gradient Grounding, HiDe, and Chain-of-Spot; corrected degradations are DyFo and ZoomEye. Graph-of-Mark, Visual Funnel, Mini-o3, and ActiveScope are not significant under this family. Human annotation of COCO-SmallColor is not available in this environment, so label noise remains a documented limitation rather than a fabricated validation.

The standard tiny-object router evaluation is grouped by scene using five cross-fitting folds. Its raw rows have no confidence field, so a confidence-constrained policy is not reported as if it had been evaluated. The available paired results are in `results/aggregated/tiny_router.json`.
