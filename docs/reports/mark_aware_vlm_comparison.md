# Mark-aware VLM comparison: protocol and execution status

## Checkpoint verification

| Model | Official source | Checkpoint used for sanity test | Format | Status |
|---|---|---|---|---|
| ViP-LLaVA | [official repository](https://github.com/WisconsinAIVision/ViP-LLaVA), [model zoo](https://github.com/WisconsinAIVision/ViP-LLaVA/blob/main/docs/MODEL_ZOO.md) | `mucai/vip-llava-7b` | merged LLaVA/Vicuna checkpoint, 28.3 GB | downloaded and loaded with the official repository loader |
| SoM-LLaVA | [official repository](https://github.com/zzxslp/SoM-LLaVA), [HF model](https://huggingface.co/zzxslp/som-llava-v1.5-13b-hf) | `zzxslp/som-llava-v1.5-13b-hf` | Hugging Face LLaVA checkpoint, 13.35B BF16 parameters | downloaded and loaded with the official HF example format |

ViP-LLaVA was released for CVPR 2024 and trains on eight prompt families
(including box, point, arrow, scribble, and mask) with varying colors, widths,
scales, transparency, and directions. Its model-zoo README identifies Vicuna
v1.5 as the base language model and states that the released weights inherit
the base-model research-use restrictions. SoM-LLaVA is the COLM 2024
`List Items One by One` project. Its README provides 7B and 13B original
LLaVA-format checkpoints and a 13B Hugging Face conversion; it states that
tagged images are optional at inference and describes the Set-of-Mark listing
training data.

## Sanity tests

The same generated ADS scene was rendered once clean and once with the
benchmark's 6-pixel magenta target box. The question was:

> Which object is at the topmost position? Answer with one color.

| Model | Clean output | Marked output | Interpretation |
|---|---|---|---|
| SoM-LLaVA 13B HF | `Red` | `Red` | HF loading and the official `USER: <image> ... ASSISTANT:` prompt execute successfully |
| ViP-LLaVA 7B | empty decoded text | empty decoded text | weights load, but the current Transformers 5.16 runtime produces an empty decode through the repository's legacy generation path; this is not a valid accuracy result |

The SoM test used the official README's HF prompt format. The current
Transformers processor does not carry the checkpoint's patch-size metadata,
so the sanity runner supplied the model's vision patch size and the default
single extra image token explicitly. This compatibility adjustment is
limited to preprocessing and is not a benchmark result.

The ViP test used the official repository's `llava_v1` conversation template,
image token, image processor, and greedy decoding. The repository warns about
the newer Transformers architecture mapping and emits missing/ unexpected
vision-key diagnostics during loading. Because the decoded answer was empty,
no ViP-LLaVA accuracy is reported and no claim is made that its protocol was
reproduced.

## Controlled comparison status

## Executed matched pilot

The new runner `scripts/mark_aware_eval.py` evaluated 30 shared ADS-Scale
scene IDs and six conditions per model. Raw predictions are in
`results/raw/mark_aware/`. The common conditions are NONE, sentence-only,
6-pixel box, 32-pixel box, and text coordinates. `NATIVE_MARK` is a
model-native condition: ViP uses a numbered visual mark but no native
training prompt claim is made; SoM uses a numeric tag at the target centre
and a tag-referenced question.

| Model | n/condition | NONE | Sentence-only | Box 6 | Box 32 | Text coordinates | Native mark |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViP-LLaVA 7B HF | 30 | 3.3% | 6.7% | 23.3% | 26.7% | 6.7% | 0% |
| SoM-LLaVA 13B HF | 30 | 53.3% | 56.7% | 20.0% | 26.7% | 56.7% | 0% |

The ViP pilot is unexpectedly low and should not be compared as a calibrated
accuracy claim to the ordinary VLMs: the official checkpoint is Vicuna/LLaVA
format and the synthetic question distribution is outside ViP-Bench. It does,
however, produce non-empty image-conditioned responses under the converted
HF implementation. Five released ViP-Bench bounding-box examples were also
reproduced with image-conditioned answers, including arithmetic and
cross-box comparison questions. Thus the 3.3% clean ADS pilot is a
task-distribution/scoring investigation target, not evidence that the model
implementation is broken.

The SoM rows in the first pilot had prompt-echo contamination in the decoded
text. The runner now strips an echoed `ASSISTANT:` prefix before scoring.
This fixes the reporting path but does not validate the marking protocol.
SoM's numeric-tag condition fails on this synthetic protocol despite clean
generation working; the tag image is a hand-drawn centre tag, not a
segmentation-derived native SoM image.

The ViP HF diagnostic is persisted in
`results/raw/mark_aware/vip_hf_diagnostics.json`. It records the prompt,
input IDs, image-token expansion, tensor shapes, attention-mask shape, prompt
length, EOS/PAD IDs, generated IDs, special-token and stripped decodes, model
dtype/device, and generation length. For the clean and boxed sanity images,
the HF model generated respectively `Red triangle</s>` and
`The red triangle.</s>` (3 and 5 new tokens). This is a meaningful
non-empty generation, but it does not by itself validate ViP's RegionBench
protocol.

The pilot aggregate is also persisted in
`results/aggregated/mark_aware_pilot.json`. It is not the requested full
600-scene evaluation. It is retained as
an actual executed compatibility and protocol result, with raw prompts and
outputs. It must not be treated as a full benchmark. Faithful native SoM
rendering remains blocked: the official `SoM/annotate_coco.py` path uses
Semantic-SAM level-2 segmentation, overlap removal, and numeric mark
placement, while the required Semantic-SAM checkpoints are not available in
the current environment. No full mark-aware benchmark was launched.
