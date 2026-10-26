# Source-to-claim traceability

| Claim family | Source evidence |
|---|---|
| Tiny marker-induced answer disruption | `results/raw/marker_study/*.jsonl`, `results/aggregated/marker_study_by_size.json`, `paper/sec/6_markers.tex` |
| Geometry dependence | `results/aggregated/geometry_model.json`, `paper/sec/7_mechanism.tex` |
| Activation intervention | `results/raw/mechanism/*.pkl`, `results/aggregated/mechanism.json`, `docs/reports/mechanism_final_validation.md` |
| Tiny routing | `results/aggregated/tiny_router.json`, `tiny_router_pairwise.json`, `docs/reports/statistical_integrity_final.md` |
| Real-image oracle markers | `results/raw/real_detector_vs_oracle/*.jsonl`, `docs/reports/real_image_final_validation.md` |
| Detector limitation | `results/raw/real_detector_vs_oracle/*.jsonl`, `results/diagnostics/detector_overlays/`, geometry tests |
| ViP-LLaVA compatibility | `results/raw/mark_aware/vip_hf_diagnostics.json`, `vip_adsscale.jsonl`, `results/aggregated/vip_fair_pilot.json` |
| SoM protocol limitation | `docs/reports/mark_aware_protocol_validation.md`, official repository scripts and checkpoint verification |
| Literature boundary | `docs/reports/novelty_review_final_verified.md`, `paper/main.bib`, `paper/sec/2_related.tex` |
| Placeholder/integrity status | `scripts/check_manuscript_placeholders.py`, `scripts/validate_research_integrity.py` |

No claim in the final narrative relies on the non-native centre-tag SoM pilot
as evidence for native SoM performance.
