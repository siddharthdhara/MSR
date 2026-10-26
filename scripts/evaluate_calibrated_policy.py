"""Held-out calibration of a model-specific marker-routing policy.

The completed large-target run contains every candidate action for each scene.
Even-numbered scenes calibrate the action lookup; odd-numbered scenes are
strictly held out for evaluation.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from collections import defaultdict
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.calibrated_policy import ACTIONS, CalibratedPolicy
from scripts.stats_util import mcnemar, wilson

DATA = ROOT / "results" / "raw" / "adsscale_large"
OUT = ROOT / "results" / "aggregated" / "calibrated_policy.json"
COSTS = {
    "NONE": 0.0,
    "TEXT_COORD": 0.5,
    "BOX6": 1.0,
    "PAD16": 1.0,
    "PAD32": 1.0,
    "ARROW": 1.0,
    "DUAL_VIEW": 2.0,
}
def correct(row: dict) -> int:
    return int(row.get("outcome") == "CORRECT")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost-weight", type=float, default=0.0)
    parser.add_argument("--min-train-gain", type=float, default=0.02)
    parser.add_argument("--selection", choices=["point", "lcb"], default="point")
    args = parser.parse_args()
    report = {}
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row

        train = [s for s in sorted(by_scene) if s % 2 == 0]
        test = [s for s in sorted(by_scene) if s % 2 == 1]
        calibration_rows = [
            by_scene[s][action]
            for s in train
            for action in ACTIONS
        ]
        policy = CalibratedPolicy.fit(
            calibration_rows,
            min_train_gain=args.min_train_gain,
            cost_weight=args.cost_weight,
            selection=args.selection,
        )
        lookup = {str(size): action for size, action in policy.result.action_by_size.items()}

        policy_correct = []
        none_correct = []
        fixed_best_correct = []
        selected = defaultdict(int)
        selected_latency = []
        for scene in test:
            none_row = by_scene[scene]["NONE"]
            size = str(int(none_row["decoy_size_px"]))
            textured = bool(none_row.get("textured", False))
            action = policy.choose(int(size), textured)
            selected[action] += 1
            policy_correct.append(correct(by_scene[scene][action]))
            none_correct.append(correct(by_scene[scene]["NONE"]))
            fixed_best_correct.append(max(correct(by_scene[scene][a]) for a in ACTIONS))
            selected_latency.append(float(by_scene[scene][action].get("latency", 0.0)))

        def pct(values: list[int]) -> float:
            return round(100 * sum(values) / len(values), 2) if values else None

        def ci(values: list[int]) -> list[float] | None:
            if not values:
                return None
            low, high = wilson(sum(values), len(values))
            return [round(100 * low, 2), round(100 * high, 2)]

        import numpy as np
        policy_array = np.array(policy_correct, dtype=bool)
        none_array = np.array(none_correct, dtype=bool)
        only_policy, only_none, p_value = mcnemar(policy_array, none_array)

        report[path.stem] = {
            "train_scenes": len(train),
            "test_scenes": len(test),
            "lookup_by_size_and_texture": lookup,
            "cost_weight": args.cost_weight,
            "min_train_gain": args.min_train_gain,
            "selection": args.selection,
            "selected_on_test": dict(selected),
            "intervention_rate": round(
                100 * (1 - selected.get("NONE", 0) / len(test)), 2
            ),
            "mean_selected_latency_seconds": round(
                sum(selected_latency) / len(selected_latency), 3
            ),
            "mean_action_cost": round(
                sum(
                    COSTS.get(
                        policy.result.action_by_size.get(
                            int(by_scene[s]["NONE"]["decoy_size_px"]), "NONE"
                        ),
                        0.0,
                    )
                    for s in test
                ) / len(test),
                3,
            ),
            "heldout_accuracy": pct(policy_correct),
            "heldout_wilson_95_ci": ci(policy_correct),
            "none_accuracy": pct(none_correct),
            "none_wilson_95_ci": ci(none_correct),
            "oracle_action_accuracy": pct(fixed_best_correct),
            "heldout_delta_vs_none_pp": round(pct(policy_correct) - pct(none_correct), 2),
            "paired_only_policy": only_policy,
            "paired_only_none": only_none,
            "paired_exact_p": p_value,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for model, result in report.items():
        print(
            model,
            f"policy={result['heldout_accuracy']:.2f}%",
            f"none={result['none_accuracy']:.2f}%",
            f"delta={result['heldout_delta_vs_none_pp']:+.2f}pp",
            f"selected={result['selected_on_test']}",
        )


if __name__ == "__main__":
    main()
