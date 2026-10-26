# Mechanism validation

## Executed evidence

The existing activation-intervention runs were re-aggregated from raw
pickles, not inferred from manuscript prose. Results cover 208 cases (104
high-contrast cases) for Qwen2.5-VL-3B, with clean, overlapping box,
edge-touching thin box, and non-overlapping arrow conditions. The Qwen
processor maps the 504-pixel image grid to 28-pixel vision patches; the
target neighbourhood is a 3x3 patch set around the target-centre token.

| Condition | Decoy-vs-stale margin | First-token yellow accuracy | Paired margin change vs clean |
|---|---:|---:|---:|
| Clean | 2.47 | 89.4% | -- |
| Box, 6 px gap | -1.02 | 47.1% | -3.49 |
| Thin box on edge | -2.13 | 43.3% | -4.60 |
| Non-overlapping arrow | 2.52 | 77.9% | +0.05 |

The box and thin-box decreases are paired and strongly supported in the
existing analysis; the arrow change is not. A held-out grouped colour probe
continues to decode the target token strongly (mean AUROC 0.995 clean, 0.998
box, 0.993 arrow), so the current evidence does not establish literal loss of
target-colour information.

## Spatial identification limit

The target neighbourhood is selected from the actual image-token grid. For
the smallest targets, the referent and marker can occupy the same or adjacent
tokens, so the 3x3 intervention is a mixed referent-plus-marker intervention,
not an isolated object intervention. Existing random-far and transpose controls
are retained in the raw mechanism records, but they do not make a mixed token
separable. Accordingly, the defensible conclusion is localized causal
sensitivity of the answer representation to the target-region token
neighbourhood. “Erasure” is not used as a claim that the object feature is
isolated and removed.

## Remaining decisive control

Object-dominated versus marker-dominated token patching requires a scene and
processor regime in which the two regions occupy disjoint image tokens. The
current 28-pixel grid and 1--8 px target population do not guarantee that
separation. The next valid run is a controlled resolution/tokenization
variation with explicit token-overlap manifests, followed by separate object,
marker, adjacent, and random-region interventions only for disjoint cases.

