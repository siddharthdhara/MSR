# Novelty review (2024--2026) — verified primary-source pass

This pass was conducted on 2026-10-26 using primary arXiv/OpenReview/CVF sources available by that date. Search records and paper abstracts were verified; claims requiring full-paper or checkpoint inspection are marked as unresolved rather than inferred.

## Verified sources and overlap

| Work | Primary source | Verified claim/protocol | Exact overlap |
|---|---|---|---|
| ViP-LLaVA: Making Large Multimodal Models Understand Arbitrary Visual Prompts | [arXiv:2312.00784](https://arxiv.org/abs/2312.00784), CVPR 2024 | Trains a model to decode arbitrary visual prompts, including red boxes and arrows; introduces ViP-Bench and evaluates region understanding on Visual7W, PointQA, and VCR. | Strong overlap in marker types and visual-prompt evaluation, but it studies capability/training rather than incremental marker-induced failure on paired tiny referents. |
| Visually Prompted Benchmarks Are Surprisingly Fragile | [arXiv:2512.17875](https://arxiv.org/abs/2512.17875) | Feng et al.; v1 was announced December 2025 and the latest submission was January 2026. Studies fragility of visually prompted benchmark evaluations and separates visual content from textual priors. | Closest benchmark-fragility overlap. The verified abstract does not establish this project’s paired target-size/distance dose response, action routing, or patching result. |
| VP-Bench: A Comprehensive Benchmark for Visual Prompting in Multimodal Large Language Models | [arXiv search record](https://arxiv.org/search/?query=VP-Bench%3A+A+Comprehensive+Benchmark+for+Visual+Prompting+in+Multimodal+Large+Language+Models&searchtype=all) | Xu et al.; the search record identifies a benchmark for fine-grained object recognition and contextual understanding with visual prompts, originally announced November 2025. | Benchmark overlap. VP-Bench and ViP-Bench are distinct names and must not be conflated. |
| Seeing but Not Believing: Probing the Disconnect Between Visual Attention and Answer Correctness in VLMs | [arXiv search record](https://arxiv.org/search/?query=Seeing+but+Not+Believing&searchtype=all) | Liu et al.; the record reports submission in October 2025, 21 pages, 10 figures, and 6 tables. It studies attention/correctness disconnects. | Mechanistic/diagnostic overlap with attention-versus-answer analysis, not marker-induced occlusion or selective routing. |
| SoM-LLaVA / Set-of-Mark training | [arXiv search](https://arxiv.org/search/?query=SoM-LLaVA&searchtype=all) | Search results identify work building on Set-of-Mark prompting and multimodal training for indexed visual objects; exact paper identifier and checkpoint still require confirmation. | Potential mark-aware baseline; no experimental claim is made until the checkpoint and official input format are pinned down. |
| Graph-of-Mark | [arXiv search](https://arxiv.org/search/?query=Graph-of-Mark&searchtype=all) | The repository audit cites a 2026 graph-based visual-prompting method; exact primary identifier still requires confirmation. | Related marker/graph prompting primitive. Its corrected ADS-Core comparison is not significant after Holm correction. |
| Seeing Small: Probing Visual Perception Limits of Vision-Language Models | Primary thesis repository record not yet uniquely resolved | The requested title could not be uniquely resolved from accessible arXiv search results. | Must not be cited as verified overlap until the thesis record is confirmed. |

## Established overlap boundary

Set-of-Mark, Graph-of-Mark, ViP/SoM-style prompting, visual search, crop/zoom agents, small-object grounding, and activation/attention analyses are established prior art. Visual markers, boxes, arrows, crops, localized tokens, and visual search are not individually novel contributions here.

## Defensible contribution

The narrower contribution is a controlled paired study of incremental marker-induced failure on answer-bearing small referents, with target-size and marker-distance analysis, model-dependent mechanistic evidence, and selective intervention evaluation. On standard tiny ADS-Scale, model-and-size routing reaches 73.59% versus 63.85% for NONE, but model-only and size-only held-out policies reach 72.11% and 73.11%; the incremental routing contribution is therefore a modest size-conditioned refinement, not the source of the full gain.

## Evidence status

| Claim | Status |
|---|---|
| Markers can harm tiny answer-bearing referents | Supported by ADS-Core/ADS-Scale and real-image transfer |
| Size and distance are useful predictors | Supported, but token-scale causality is not fully identifiable |
| Activation patching localizes a causal contribution | Supported for tested architectures, not universal |
| Selective paired routing improves held-out accuracy | Supported by cross-fitted paired uplift and clustered bootstrap |
| Model-and-size routing is uniquely responsible for the tiny-object gain | Not supported; model-only and size-only baselines explain most of the gain |
| Universal routing is safe | Rejected |
| Boxes/arrows/coordinates are novel primitives | Rejected |

## Required final literature work

Before submission, verify the exact SoM-LLaVA and Graph-of-Mark identifiers/checkpoints, locate the Seeing Small thesis record, and inspect the full VP-Bench and visual-prompt fragility papers. Do not claim “first.” The paper should state that visual-prompt fragility and marker prompting are prior art; its defensible increment is the controlled tiny-referent paired effect, model/size-conditioned mitigation analysis, and corrected selective-policy evaluation.
