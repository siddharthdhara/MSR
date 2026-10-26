# Real-image final validation

## Scope

The final natural-image evidence separates oracle marker interference from
detector localization. Florence-2 is not treated as a successful
referent-grounding method because its V*Bench localization was poor.

## Oracle-marker pilot

The matched Qwen2.5-VL-3B evaluation contains 50 V*Bench and 50 TreeBench
questions, with raw records in
`results/raw/real_detector_vs_oracle/`. Accuracy changes are paired by
question; intervals are scene/question bootstrap intervals.

| Dataset | NONE | Oracle box | Oracle box Δ (95% CI) | Oracle text | Oracle text Δ (95% CI) |
|---|---:|---:|---:|---:|---:|
| V*Bench (n=50) | 74% | 54% | −20 pp [−36, −4] | 82% | +8 pp [+2, +16] |
| TreeBench (n=50) | 12% | 14% | +2 pp [−6, +10] | 8% | −4 pp [−12, +4] |

On V*Bench, the oracle box caused 15 correct-to-wrong and 5
wrong-to-correct transitions. On TreeBench it caused 2 and 3, respectively.
These results support a real-image marker-interference signal on V*Bench,
but not a universal natural-image effect.

The non-overlapping geometry is limited by the available annotation and
marker runner: the oracle condition is an explicit box intervention, while
the detector condition is a localization diagnostic. No detector result is
used to claim referent-directed improvement.

## Detector limitation

Florence-2 returned candidates for every item, but mean best IoU was 0.010
on V*Bench (0% at IoU 0.5) and 0.327 on TreeBench (34% at IoU 0.5).
Coordinate conversion, resizing, clipping, IoU, and 100 visual overlays are
verified. Relation-aware selection and gated SAM3 evaluation were not
completed and are not required for the central oracle-marker claim.

## COCO-SmallColor

COCO-SmallColor remains rule-labelled and lacks independent human
adjudication. It is retained as auxiliary evidence only; no corrected
human-validated accuracy is reported.
