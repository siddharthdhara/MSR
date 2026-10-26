# CVPR 2027 execution checklist

| ID | Priority | Dependency | Status | Evidence / next action |
|---|---|---|---|---|
| P0.1 | P0 | Raw ADS-Scale | VERIFIED | Large-target router uses 9 models x 600 scenes; standard ADS-Scale is a distinct 600-scene, six-size population. Reconciliation documented in `docs/reports/statistical_integrity_audit.md`. |
| P0.2 | P0 | Split code | VERIFIED | Conditions are grouped by scene; even/odd and five-fold policies are deterministic. Integrity assertions added in `scripts/validate_research_integrity.py`. |
| P0.3 | P0 | Router implementation | VERIFIED | Constrained action selection and paired-uplift abstention tested, including boundary cases. |
| P0.4 | P0 | Statistical scripts | COMPLETED | Recomputed exact McNemar tests from raw records; Holm correction over 22 matched-control comparisons leaves 4 improvements and 2 degradations. |
| P0.5 | P0 | COCO labels | BLOCKED | Human annotation is not available autonomously; export/describe annotation protocol and retain current labels as a limitation. |
| N1 | P1 | Literature access | RUNNING | Verify closest 2024--2026 work and update novelty matrix; do not claim first without sources. |
| E1 | P1 | Existing raw results | COMPLETED | Marker, size, gap, geometry, mechanism, real-image, and router results already present. |
| E2 | P1 | Router analyses | VERIFIED | Calibration, paired uplift, baselines, cost frontier, risk coverage, transfer, and interpolation regenerated. |
| E2-tiny | P0 | Standard ADS-Scale raw rows | COMPLETED | Grouped five-fold tiny-object router evaluation completed for all 9 models and 600 scenes/model; detailed per-bin output is `results/aggregated/tiny_router.json`. |
| E2-tiny-stat | P0 | E2-tiny | COMPLETED | Reconstructed raw rows, wrote nine grouped manifests, computed clustered bootstrap/McNemar uncertainty, model-only and size-only held-out baselines, action agreement, and paired-uplift lower-bound sensitivity in `results/aggregated/tiny_router_statistics.json`. |
| E2-tiny-pairwise | P0 | E2-tiny-stat | VERIFIED | Scene-clustered pooled comparisons are in `results/aggregated/tiny_router_pairwise.json`: model-and-size beats size-only by +0.48 pp (95% CI [+0.07,+0.89], Holm p=0.0221), beats model-only by +1.48 pp (CI [+0.94,+2.02]), and model-only is below size-only by -1.00 pp (CI [-1.41,-0.59]). Intervals condition on cross-fitted policy choices and do not include refit uncertainty. |
| E3 | P1 | New GPU runs | QUALIFIED | ViP-LLaVA fair 30-scene paired pilot is summarized in `results/aggregated/vip_fair_pilot.json`; its 3.3% clean baseline prevents a marker-fragility claim. Native SoM remains blocked by the official legacy dependency stack; no native SoM benchmark is claimed. |
| R2 | P1 | Existing real-image loaders | QUALIFIED | Oracle-marker results are finalized for 50 V*Bench + 50 TreeBench questions; Florence-2 remains a negative localization diagnostic. XYWH-to-XYXY conversion, resize scaling, clipping, IoU tests, and 100 overlays are verified. |
| M2 | P1 | Existing mechanism pickles | VERIFIED | Re-aggregated 208 Qwen2.5-VL-3B cases with token geometry, mixed-token limit, colour-probe AUROC, patch restoration/corruption and controls. Report: `docs/reports/mechanism_validation.md`. Separate object/marker tokens are not guaranteed for 1--8 px targets. |
| M1 | P1 | Existing mechanism outputs | COMPLETED | Three architectures, activation patching, margins, and controls are present; stronger localization remains a limitation. |
| R1 | P1 | Real-image labels | PARTIAL | Existing V*Bench, TreeBench, and COCO-SmallColor evaluations verified structurally; human label adjudication remains blocked. |
| B1 | P1 | Baseline raw outputs | PARTIAL | Published-method audit exists; official-protocol deviations and corrected multiplicity need explicit report. |
| PAPR | P1 | Verified evidence | COMPLETED | Main/supplement rebuilt with official CVPR 2027 v1 style, LLM Usage Statement, tiny/large router table, corrected proposition/proof, and no unresolved placeholders or layout warnings. |
| QC | P0 | Build/tests | VERIFIED | 24 routing/integrity-related tests pass; PDFs compile. Remaining formal-section overfull equations are pre-existing. |
| P7-paper | P0 | Verified evidence | INTEGRATED | Title, abstract, related work, mechanism interpretation, limitations, and conclusion now use the qualified answer-disruption narrative. Final traceability and statistical reports are in `docs/reports/`. |
