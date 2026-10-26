# Tiny-router statistical audit

## Primary comparison

The primary unit is the original scene within a fixed model. A 10,000-replicate bootstrap resamples scenes within model; it does not treat the 5,400 model-scene observations as independent draws from a population. Models are treated as fixed evaluated systems, and the macro is the unweighted mean over their aligned scene rows.

| Policy | Accuracy | Delta vs NONE | Clustered bootstrap 95% CI |
|---|---:|---:|---:|
| NONE | 63.85% | -- | -- |
| Always text coordinates | 70.20% | +6.35 pp | [+5.41, +7.33] |
| Global/model-only fixed action | 72.11% | +8.26 pp | [+7.22, +9.30] |
| Size-only action | 73.11% | +9.26 pp | [+8.26, +10.28] |
| Model-and-size calibrated | 73.59% | +9.74 pp | [+8.83, +10.67] |
| Paired-uplift | 73.59% | +9.74 pp | [+8.83, +10.67] |
| Per-scene oracle | 79.72% | +15.87 pp | [+14.91, +16.85] |

Exact paired McNemar tests and Holm-adjusted secondary comparisons are stored in `results/aggregated/tiny_router_statistics.json`. The model-and-size versus model-only improvement is only 1.48 percentage points, so the paper presents model-and-size routing as a modest size-conditioned refinement rather than attributing the full gain to size routing. The clustered bootstrap interval for model-and-size versus always text coordinates is [+2.69, +4.09] pp.

## Priority-0 pairwise router comparisons

The new pairwise analysis fits each policy on four folds and evaluates the
held-out fold. For pooled inference, the bootstrap resamples the 600 shared
scene IDs and averages the paired differences over the nine fixed models
within each scene; thus repeated model evaluations are not treated as
independent scene families. Exact McNemar p-values are reported on the
aligned 5,400 model-scene pairs, with the three prespecified pairwise tests
Holm-adjusted.

| Comparison | Delta (pp) | Scene-clustered 95% CI (pp) | Exact McNemar p | Holm p |
|---|---:|---:|---:|---:|
| Model-and-size vs size-only | +0.48 | [+0.07, +0.89] | 0.0221 | 0.0221 |
| Model-and-size vs model-only | +1.48 | [+0.94, +2.02] | <0.000001 | <0.000001 |
| Model-only vs size-only | -1.00 | [-1.41, -0.59] | <0.000002 | <0.000003 |

The model-and-size refinement over size-only is small but positive under the
scene-clustered interval and remains significant in this prespecified
three-comparison family. The effect is heterogeneous: it is positive for
half-widths 2--3 px, negligible at 4 px, and negative at 6--8 px. The
reported intervals condition on the cross-fitted policies selected from the
training folds; they quantify held-out outcome uncertainty and do not include
the additional uncertainty of refitting the policy-selection procedure.

## Policy equivalence

The calibrated and paired-uplift policies have identical macro accuracy on this population. The action-agreement matrix in the aggregate output records the selected action by model, fold, and size. This equality is expected where paired uplift is computed as action correctness minus the same `NONE` correctness: subtracting the baseline preserves action ranking. The paired-uplift policy is retained as a safety-oriented formulation, not claimed as an independently validated source of additional accuracy.

## Negative model

LLaVA-OV-0.5B is the only model with a negative model-and-size change: -0.50 pp relative to `NONE`. Its model-only change is -1.50 pp. The clustered fold results and prespecified paired-bootstrap lower-bound variants are in the aggregate JSON; conservative lower-bound selection avoids intervention for this model at the tested safety levels.

## Uncertainty-aware selection

The lower-bound variant uses a calibration-only scene-paired bootstrap 2.5th percentile and prespecified safety levels 0, .01, .02, and .05. It is an empirical conservative selector, not a population-level safety guarantee. It is reported for sensitivity analysis and does not replace the primary point-estimate router.
