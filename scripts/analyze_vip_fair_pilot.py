"""Summarize the preregistered 30-scene ViP-LLaVA compatibility pilot."""
from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw/mark_aware/vip_adsscale.jsonl"
OUT = ROOT / "results/aggregated/vip_fair_pilot.json"


def bootstrap(values: list[float], seed: int = 17, n: int = 10000) -> list[float]:
    rng = random.Random(seed)
    samples = []
    for _ in range(n):
        samples.append(sum(rng.choice(values) for _ in values) / len(values))
    samples.sort()
    return [samples[int(0.025 * n)], samples[int(0.975 * n) - 1]]


def main() -> None:
    rows = [json.loads(line) for line in RAW.read_text().splitlines() if line.strip()]
    by = {(r["scene"], r["condition"]): r for r in rows}
    conditions = ["SENT_ONLY", "BOX6", "PAD32", "TEXT_COORD", "NATIVE_MARK"]
    result = {
        "model": "llava-hf/vip-llava-7b-hf",
        "n_scenes": len({r["scene"] for r in rows}),
        "eligibility": "All 30 predetermined ADS-Scale scenes; no answer-based filtering.",
        "conditions": {},
    }
    for condition in conditions:
        pairs = []
        for scene in sorted({r["scene"] for r in rows}):
            clean = by[(scene, "NONE")]["outcome"] == "CORRECT"
            marked = by[(scene, condition)]["outcome"] == "CORRECT"
            pairs.append({
                "scene": scene,
                "size_px": by[(scene, "NONE")]["decoy_size_px"],
                "clean": int(clean),
                "marked": int(marked),
            })
        diffs = [p["marked"] - p["clean"] for p in pairs]
        result["conditions"][condition] = {
            "n": len(pairs),
            "clean_accuracy": sum(p["clean"] for p in pairs) / len(pairs),
            "marked_accuracy": sum(p["marked"] for p in pairs) / len(pairs),
            "correct_to_wrong": sum(p["clean"] == 1 and p["marked"] == 0 for p in pairs),
            "wrong_to_correct": sum(p["clean"] == 0 and p["marked"] == 1 for p in pairs),
            "paired_delta": sum(diffs) / len(diffs),
            "cluster_bootstrap_95ci": bootstrap(diffs),
            "by_size": {
                str(size): {
                    "n": sum(p["size_px"] == size for p in pairs),
                    "clean_accuracy": sum(p["clean"] for p in pairs if p["size_px"] == size)
                    / sum(p["size_px"] == size for p in pairs),
                    "marked_accuracy": sum(p["marked"] for p in pairs if p["size_px"] == size)
                    / sum(p["size_px"] == size for p in pairs),
                }
                for size in sorted({p["size_px"] for p in pairs})
            },
        }
    OUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
