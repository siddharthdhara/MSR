# Experiment inventory

## Verified existing evidence

- ADS-Core marker, sentence-only, box, arrow, text-coordinate, and size studies.
- Standard ADS-Scale six-size marker and mitigation studies.
- Large-target ADS-Scale paired action matrix for nine VLMs.
- Model-specific calibrated routing with held-out odd scenes.
- Cross-fitted paired-uplift routing with bootstrap intervals.
- Risk--coverage and cost--accuracy frontiers.
- Leave-one-size-out nearest-bin interpolation.
- Frozen transfer to V*Bench, TreeBench, and COCO-SmallColor.
- Three-architecture activation/margin mechanism analysis.
- Published visual-search method audit and qualitative grid.
- Standard ADS-Scale tiny-object grouped five-fold router evaluation, including per-model/per-bin fixed policies, calibrated routing, paired-uplift routing, geometry-only routing, and oracle upper bounds (`results/aggregated/tiny_router.json`).
- Tiny-router integrity manifests, clustered bootstrap/McNemar uncertainty, model-only and size-only baselines, action agreement, and calibration-only lower-bound sensitivity (`results/aggregated/tiny_router_statistics.json`).

## Generated publication artifacts

- `results/tables/table_router_baselines.tex`
- `paper/figures/fig_router_risk_coverage.pdf`
- `results/aggregated/{calibrated_policy,cross_dataset_policy,risk_constrained_policy,risk_coverage,risk_transfer,router_baselines,router_frontier}.json`

## Not verified or blocked

- Human annotation/adjudication of COCO-SmallColor.
- Direct evaluation of mark-aware checkpoints such as ViP-LLaVA/SoM-LLaVA.
- A faithful reproduction of a published adaptive router under identical protocol.
- Corrected multiplicity table for all published-method audit contrasts.
- Full colour/stroke/marker-type sweep across all nine models.
- Confidence-constrained routing on standard ADS-Scale: blocked by missing confidence fields in the raw rows.
