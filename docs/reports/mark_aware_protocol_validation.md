# Mark-aware protocol validation

## Decision

The mark-aware comparison is **not ready for a full benchmark**. ViP-LLaVA
passed an implementation positive control, while the native SoM-LLaVA
protocol remains blocked. The existing 30-scene values are retained as pilot
records only.

## ViP-LLaVA

The Hugging Face checkpoint `llava-hf/vip-llava-7b-hf` generated
image-conditioned answers on clean and boxed synthetic sanity images. Five
released ViP-Bench bounding-box examples were also reproduced with meaningful
answers, including arithmetic and cross-box comparison questions. This rules
out a universally broken processor or generation path.

The 3.3% clean accuracy in the ADS-Scale pilot is therefore not interpreted
as marker-induced fragility. The pilot uses tiny synthetic objects and
questions outside the released ViP-Bench distribution; answer parsing,
task difficulty, and distribution shift remain plausible contributors.

## SoM-LLaVA

The official annotation implementation uses Semantic-SAM level-2
segmentation, overlap removal, numeric labels, and mark rendering. The
current synthetic runner instead places a numeric tag at the target centre.
That is an explicitly artificial centre-tag stress test, not native SoM
annotation. The required Semantic-SAM checkpoints are not available in the
environment, so no native-protocol accuracy claim is made.

This availability claim was rechecked on 2026-10-26. The official
`swint_only_sam_many2many.pth` release URL returned HTTP 302 followed by HTTP
200 and downloaded successfully:

- Size: 212,401,739 bytes
- SHA-256:
  `cc2abda0fd77b56ea65a37fde6180fcf545c8e6b8ca644bcb19cf2cafacf1281`
- Deserialization: successful with `torch.load`; top-level key: `model`

The official Semantic-SAM repository was cloned and installed editable in the
project environment. Its demo could not start because the environment lacks
the repository's legacy `detectron2` fork. The SoM demo additionally imports
the separate `seem` package and expects SEEM/SAM checkpoints. Installing the
checkpoint alone therefore does not reproduce the official image-marking
pipeline. The exact attempted entry point was
`/tmp/Semantic-SAM/demo_auto_generation.py --help`; it failed before model
construction at the missing dependency boundary. This is an environment
compatibility blocker, not a failed or inaccessible release asset.

The SoM runner now removes an echoed `ASSISTANT:` prompt prefix before
scoring. This repairs a reporting defect in the pilot raw-output path but
does not convert the centre-tag images into native SoM examples.

## Reproducible evidence

- ViP diagnostics: `results/raw/mark_aware/vip_hf_diagnostics.json`
- Matched pilot raw rows:
  `results/raw/mark_aware/vip_adsscale.jsonl` and
  `results/raw/mark_aware/som_adsscale.jsonl`
- Pilot aggregate: `results/aggregated/mark_aware_pilot.json`
- Runner: `scripts/mark_aware_eval.py`
- Downloaded checkpoint: `/tmp/som-checkpoints/swint_only_sam_many2many.pth`

No 600-scene mark-aware benchmark was launched. The next valid gate is to
obtain the official segmentation dependencies/checkpoints, reproduce at
least one released native SoM example, and then rerun the matched
comparison with cleaned answer parsing.
