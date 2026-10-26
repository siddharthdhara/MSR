# Real detector versus oracle boxes

## Executed expanded pilot

The existing V*Bench and TreeBench loaders were used without changing their
released image/question records. Images were resized with the established
dataset long-side settings (1792 px), and the existing Qwen2.5-VL-3B
greedy-answer/scoring path was used. The detector was
`florence-community/Florence-2-large-ft`, run with
`<CAPTION_TO_PHRASE_GROUNDING>` and the dataset category as the grounding
prompt. For each item, all category-conditioned boxes returned by the
detector are passed through for detector-box and detector-coordinate
conditions; no box is selected using ground-truth IoU. Raw records are in
`results/raw/real_detector_vs_oracle/`.

| Dataset | n | NONE | Oracle box | Detector box | Oracle coordinates | Detector coordinates | Detector found | Mean best IoU | IoU >= .5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V*Bench | 50 | 74% | 54% | 78% | 82% | 80% | 100% | 0.010 | 0% |
| TreeBench | 50 | 12% | 14% | 18% | 8% | 12% | 100% | 0.327 | 34% |

These are pilot estimates, not publication-quality benchmark claims. The
detector returned at least one box for every item, but localization quality
is highly dataset-dependent: no V*Bench item reached IoU 0.5, while 34% of
TreeBench items did. Thus “detector found a box” is not equivalent to
“target correctly localized.” The pilot has no detector confidence field
because this Florence-2 API exposes boxes and labels but not a calibrated
score in the adapter.

The end-to-end detector condition includes localization errors. The
conditional-localization analysis is represented by the `iou` field and can
be restricted to IoU >= 0.5; it must not replace the unconditional result.
COCO-SmallColor was not included in this pilot because its colour labels are
rule-based and independent adjudication is still unavailable.

## Limitations and next executable step

The expanded pilot removes the earlier first-box selection artifact, but it
does not solve referent selection when a category has multiple candidates.
A full study should use detector-native confidence ranking (SAM3 exposes
scores), relation-aware symbolic selection for leftmost/rightmost questions,
and report all returned candidates, misses, IoU, and confidence-stratified
accuracy. The existing SAM3 detector
adapter is available in `ads/models/sam3_detector.py`; it is gated and should
be run only after the authorized HF environment is active.

## Coordinate audit and visual evidence

The V*Bench loader follows the released annotation convention:
`[x, y, width, height]` is converted to `[x1, y1, x2, y2]` before detector
comparison. TreeBench records are already loaded as corner coordinates. The
evaluation then scales every corner coordinate by the exact original-to-
resized image width and height ratios and clips diagnostic boxes to image
boundaries. Unit tests cover the conversion, resize, clipping, and identical
box IoU cases in `tests/unit/test_detector_geometry.py`.

Ground-truth (green) and all detector candidates (magenta) were rendered for
all 100 evaluated images:
`results/diagnostics/detector_overlays/`. These overlays are diagnostic
artifacts, not additional annotations or an answer-based selection mechanism.
