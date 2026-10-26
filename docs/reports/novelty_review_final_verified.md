# Novelty review: final verified matrix

Verified 2026-10-26 against the primary arXiv HTML records and official
repositories. The paper does not claim that visual markers, prompt fragility,
resolution sensitivity, or calibrated routing were first introduced here.

| Central claim | Closest prior result | Exact overlap | What this work adds | Missing direct comparison / required narrowing |
|---|---|---|---|---|
| A marker can disrupt VLM answers | Set-of-Mark; ViP-LLaVA; SoM-LLaVA | All use visual marks or indexed regions to influence grounding. ViP-LLaVA trains arbitrary visual-prompt interpretation; SoM-LLaVA trains listing/indexed-region use. | A paired counterfactual in which the same answer-bearing small referent is visible before and after a non-occluding edit. | Native SoM-LLaVA comparison remains unavailable; generality is limited to tested VLMs and marker styles. |
| Visual-prompt results depend on marker design | VP-Bench, arXiv:2511.11438, accepted AAAI 2026 | VP-Bench evaluates visual-prompting tasks under multiple marker formats and studies prompt interpretation. | Size/distance dose response for tiny referents plus matched correct-to-wrong transitions. | No claim that marker-design sensitivity is new. |
| Benchmark fragility can reflect prompt/textual controls | Visually Prompted Benchmarks Are Surprisingly Fragile, arXiv:2512.17875 | Studies visually prompted benchmark instability and controls for visual content versus textual priors. | Sentence-only and text-coordinate controls in a small-referent paired intervention. | Our synthetic distribution is narrower; the paper now cites this as closest fragility prior art. |
| Marker/graph prompting can improve spatial reasoning | Graph-of-Mark, arXiv:2603.06663 | Uses graph-structured visual prompting. | Tests whether a marker itself harms answer access, independent of graph reasoning. | Published-method audit is supplementary and not a novelty claim. |
| Attention/representation may dissociate from answers | Seeing but Not Believing, ICLR 2026 record | Studies attention/correctness disconnects. | Marker-conditioned activation interventions and a colour-probe diagnostic. | Probe/patching cannot isolate object from marker for the smallest targets; claims are narrowed to localized answer sensitivity. |
| Small-object perception depends on resolution/tokenization | V*, ViCrop and high-resolution visual-search literature | Improves access to small visual evidence through search, zoom or resolution. | Holds scene content fixed and changes only a visual marker near an already visible referent. | No claim of a new token-grid phenomenon. |
| Selective mitigation | Existing adaptive visual-search and routing methods | Select actions based on model/task state. | Cross-fitted empirical marker avoidance with model/size baselines and uncertainty. | Model-and-size adds only +0.48 pp over size-only; routing is presented as practical mitigation, not a new algorithmic primitive. |

## Final narrative decision

The defensible contribution is: **a non-occluding visual marker can disrupt a
VLM's answer about a small referent that is answerable without the marker; the
effect depends on referent/marker geometry, and localized interventions
change answer sensitivity even when colour information remains decodable.**
“Erasure” is retained only as historical shorthand in raw experiment names;
the title and claims use *disrupt*, *interference*, and *evidence binding*.

## Bibliographic verification

- ViP-LLaVA: arXiv:2312.00784, CVPR 2024; arbitrary visual prompts and
  ViP-Bench.
- SoM-LLaVA: arXiv:2404.16375, COLM 2024; list-items-one-by-one training
  and SoM-aware evaluation.
- VP-Bench: arXiv:2511.11438, accepted AAAI 2026.
- Visual prompt fragility: arXiv:2512.17875.
- Graph-of-Mark: arXiv:2603.06663.

Unresolved or weakly identified papers are not used to support a novelty
claim. The bibliography and related-work section now distinguish VP-Bench
from the later visual-prompt-fragility paper.
