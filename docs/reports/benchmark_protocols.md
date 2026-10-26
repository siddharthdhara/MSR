# Benchmark protocols

The primary router evidence uses `results/raw/adsscale_large/*.jsonl`: 9 models, 600 deterministic scenes per model, 11 conditions, five target half-widths with 120 scenes each. All candidate actions are evaluated on the same scene and answer prompt family. Raw rows include scene, condition, size, texture, answer, outcome, latency, and policy metadata.

The standard ADS-Scale run is separate and uses 600 scenes over half-widths 1, 2, 3, 4, 6, and 8 px. It explains the low small-object accuracies and must not be mixed with large-target router denominators.

Real-image transfer uses existing V*Bench, TreeBench, and COCO-SmallColor JSONL files. Frozen policies are fitted from synthetic calibration rows and do not use real-image labels for action selection.

All routing comparisons use greedy decoding and the repository VLM wrappers. Reproduction commands are listed in `paper/sec/s6_repro.tex`.
