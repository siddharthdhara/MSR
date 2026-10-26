"""Evaluate cost/accuracy frontiers and leave-one-size-out routing.

All decisions are fit on even-indexed scenes. Odd scenes remain untouched.
The leave-one-size-out result tests whether a policy can interpolate to a
target-size bin omitted from calibration.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.calibrated_policy import ACTIONS, DEFAULT_ACTION_COSTS, CalibratedPolicy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "raw" / "adsscale_large"
OUT = ROOT / "results" / "aggregated" / "router_frontier.json"


def load(path: Path):
    rows = [json.loads(line) for line in path.open() if line.strip()]
    by_scene = defaultdict(dict)
    for row in rows:
        if row["condition"] in ACTIONS:
            by_scene[int(row["scene"])][row["condition"]] = row
    return by_scene


def evaluate(by_scene, policy, scenes, nearest=False):
    selected = []
    for scene in scenes:
        size = int(by_scene[scene]["NONE"]["decoy_size_px"])
        action = policy.choose_nearest(size) if nearest else policy.choose(size)
        row = by_scene[scene][action]
        selected.append(
            {
                "correct": int(row["outcome"] == "CORRECT"),
                "cost": DEFAULT_ACTION_COSTS[action],
                "action": action,
            }
        )
    none_accuracy = sum(
        int(by_scene[s]["NONE"]["outcome"] == "CORRECT") for s in scenes
    ) / len(scenes)
    return {
        "accuracy": round(100 * sum(r["correct"] for r in selected) / len(selected), 2),
        "none_accuracy": round(100 * none_accuracy, 2),
        "delta_pp": round(
            100 * sum(r["correct"] for r in selected) / len(selected)
            - 100 * none_accuracy,
            2,
        ),
        "mean_cost": round(sum(r["cost"] for r in selected) / len(selected), 3),
        "intervention_rate": round(
            100 * sum(r["action"] != "NONE" for r in selected) / len(selected), 2
        ),
        "selected": dict(
            (action, sum(r["action"] == action for r in selected))
            for action in ACTIONS
            if any(r["action"] == action for r in selected)
        ),
    }


def main():
    report = {"frontier": {}, "leave_one_size_out": {}}
    for path in sorted(DATA.glob("*.jsonl")):
        model = path.stem
        by_scene = load(path)
        train_scenes = [s for s in by_scene if s % 2 == 0]
        test_scenes = [s for s in by_scene if s % 2 == 1]
        frontier = {}
        for cost_weight in (0.0, 0.005, 0.01, 0.02, 0.05):
            rows = [
                by_scene[s][action]
                for s in train_scenes
                for action in ACTIONS
            ]
            policy = CalibratedPolicy.fit(
                rows,
                min_train_gain=0.02,
                cost_weight=cost_weight,
            )
            frontier[str(cost_weight)] = evaluate(by_scene, policy, test_scenes)
        report["frontier"][model] = frontier

        loo = {}
        sizes = sorted(
            {int(by_scene[s]["NONE"]["decoy_size_px"]) for s in train_scenes}
        )
        for omitted in sizes:
            rows = [
                by_scene[s][action]
                for s in train_scenes
                if int(by_scene[s]["NONE"]["decoy_size_px"]) != omitted
                for action in ACTIONS
            ]
            policy = CalibratedPolicy.fit(rows, min_train_gain=0.02, cost_weight=0.01)
            heldout = [
                s for s in test_scenes
                if int(by_scene[s]["NONE"]["decoy_size_px"]) == omitted
            ]
            loo[str(omitted)] = (
                evaluate(by_scene, policy, heldout, nearest=True) if heldout else None
            )
        report["leave_one_size_out"][model] = loo

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
