# Mechanism validation: final interpretation

The raw activation records cover 208 Qwen2.5-VL-3B cases and compare clean,
6-pixel-gap box, edge-touching thin box, and non-overlapping arrow conditions.
Clean margin is +2.47 and first-token yellow accuracy is 89.4%; the box and
thin-box margins are −1.02 and −2.13 with 47.1% and 43.3% first-token
accuracy. The arrow margin is +2.52 with 77.9% accuracy.

The colour probe remains highly decodable (AUROC 0.995 clean, 0.998 box,
0.993 arrow). This falsifies a strong claim that marking removes all
target-colour information. The 28-pixel vision grid also means that the
smallest referent and marker can share or touch tokens, so the existing 3x3
patch is not object-only.

## Final claim

The evidence supports **localized answer sensitivity and possible
evidence-binding/readout interference**. It does not distinguish, for the
smallest targets, between feature interference and incorrect referent
binding, and it does not establish literal visual-feature erasure.

The manuscript now states this limitation explicitly. A randomized-colour,
scene-disjoint probe would be useful but is not necessary to preserve the
narrowed claim; no additional broad mechanism sweep is treated as required
for submission.
