# Statistical integrity: final submission pass

- ADS-Core/ADS-Scale paired comparisons use exact McNemar tests with Holm
  correction over the declared matched-control family.
- Tiny routing results are grouped by scene and cross-fitted:
  NONE 63.85%, always-text 70.20%, model-only 72.11%, size-only 73.11%,
  model-and-size 73.59%, per-scene oracle 79.72%.
- Model-and-size versus size-only is +0.48 pp with clustered 95% CI
  [+0.07, +0.89], Holm p=0.0221. This interval conditions on the fitted
  cross-validation policies and excludes refit uncertainty.
- The routing narrative now treats the model-conditioned refinement as
  modest and heterogeneous, not as a fundamentally new algorithm.
- Real-image oracle-marker intervals are paired by question and reported
  separately from detector IoU/localization.
- The ViP pilot uses all 30 predetermined scenes with no answer-based
  eligibility filtering; its low clean baseline is not interpreted as
  marker fragility.
- COCO-SmallColor remains explicitly rule-based and unaudited by independent
  human annotators.

Validation commands:

```
python3 -m pytest -q
scripts/validate_research_integrity.py
scripts/check_manuscript_placeholders.py
```
