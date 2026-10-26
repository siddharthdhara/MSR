"""Evaluate matched routing policies on the standard 1--8 px ADS-Scale run."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.calibrated_policy import ACTIONS, CalibratedPolicy
from ads.risk_constrained_policy import RiskConstrainedPolicy

DEFAULT_DATA = ROOT / "results" / "raw" / "adsscale"
DEFAULT_OUT = ROOT / "results" / "aggregated" / "tiny_router.json"
FIXED_ACTIONS = ("NONE", "BOX6", "ARROW", "TEXT_COORD", "DUAL_VIEW")


def correct(row: dict) -> int:
    return int(row.get("outcome") == "CORRECT")


def grouped_fold(scene: int) -> int:
    return (scene // 5) % 5


def summarize(values: list[int]) -> float:
    return round(100 * sum(values) / len(values), 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    report: dict = {
        "protocol": {
            "population": "standard ADS-Scale",
            "target_size_bins": [1, 2, 3, 4, 6, 8],
            "fold_assignment": "fold=(scene//5)%5",
            "grouping": "all conditions for a scene remain in one fold",
            "confidence_constrained": "not_available: raw rows contain no confidence field",
        },
        "models": {},
    }
    macro: dict[str, list[float]] = defaultdict(list)

    for path in sorted(args.data.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene: dict[int, dict[str, dict]] = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        required = set(ACTIONS)
        missing = {
            scene: sorted(required - set(actions))
            for scene, actions in by_scene.items()
            if required - set(actions)
        }
        if missing:
            raise RuntimeError(f"{path.name}: missing actions in {len(missing)} scenes")

        model_report = {"scenes": len(by_scene), "bins": {}, "folds": {}}
        for fold in range(5):
            train_scenes = [s for s in by_scene if grouped_fold(s) != fold]
            test_scenes = [s for s in by_scene if grouped_fold(s) == fold]
            train = [by_scene[s][a] for s in train_scenes for a in ACTIONS]
            point = CalibratedPolicy.fit(train, min_train_gain=0.02)
            uplift = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
            fold_values = {
                "NONE": [correct(by_scene[s]["NONE"]) for s in test_scenes],
                "calibrated": [
                    correct(by_scene[s][point.choose(int(by_scene[s]["NONE"]["decoy_size_px"]))])
                    for s in test_scenes
                ],
                "paired_uplift": [
                    correct(by_scene[s][uplift.choose(int(by_scene[s]["NONE"]["decoy_size_px"]))])
                    for s in test_scenes
                ],
                "oracle": [
                    max(correct(by_scene[s][a]) for a in ACTIONS)
                    for s in test_scenes
                ],
            }
            for action in FIXED_ACTIONS:
                fold_values[f"always_{action.lower()}"] = [
                    correct(by_scene[s][action]) for s in test_scenes
                ]
            fold_values["geometry_only"] = [
                correct(by_scene[s]["BOX6" if int(by_scene[s]["NONE"]["decoy_size_px"]) >= 32 else "NONE"])
                for s in test_scenes
            ]
            model_report["folds"][str(fold)] = {
                name: summarize(values) for name, values in fold_values.items()
            }
            for name, values in fold_values.items():
                macro[name].extend(values)

        for size in sorted({int(r["decoy_size_px"]) for r in rows}):
            scenes = [
                s for s in by_scene
                if int(by_scene[s]["NONE"]["decoy_size_px"]) == size
            ]
            # Per-bin fixed policies and the grouped cross-fitted policies.
            bin_values = {}
            for action in FIXED_ACTIONS:
                bin_values[f"always_{action.lower()}"] = summarize(
                    [correct(by_scene[s][action]) for s in scenes]
                )
            bin_values["oracle"] = summarize(
                [max(correct(by_scene[s][a]) for a in ACTIONS) for s in scenes]
            )
            cross_calibrated = []
            cross_uplift = []
            for fold in range(5):
                train_scenes = [s for s in by_scene if grouped_fold(s) != fold]
                test_scenes = [
                    s for s in scenes if grouped_fold(s) == fold
                ]
                train = [by_scene[s][a] for s in train_scenes for a in ACTIONS]
                point = CalibratedPolicy.fit(train, min_train_gain=0.02)
                uplift = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
                cross_calibrated.extend(
                    correct(
                        by_scene[s][
                            point.choose(int(by_scene[s]["NONE"]["decoy_size_px"]))
                        ]
                    )
                    for s in test_scenes
                )
                cross_uplift.extend(
                    correct(
                        by_scene[s][
                            uplift.choose(int(by_scene[s]["NONE"]["decoy_size_px"]))
                        ]
                    )
                    for s in test_scenes
                )
            bin_values["calibrated"] = summarize(cross_calibrated)
            bin_values["paired_uplift"] = summarize(cross_uplift)
            bin_values["none"] = bin_values["always_none"]
            model_report["bins"][str(size)] = bin_values
        report["models"][path.stem] = model_report

    report["macro_cross_fitted"] = {
        name: summarize(values) for name, values in sorted(macro.items())
    }
    large_path = ROOT / "results" / "aggregated" / "router_baselines.json"
    if large_path.exists():
        large = json.loads(large_path.read_text()).get("_macro", {})
        report["matched_population_comparison"] = {
            "standard_tiny_1_to_8px": report["macro_cross_fitted"],
            "large_target_16_to_80px": large,
            "interpretation": (
                "Both populations use the same candidate-action definitions and "
                "scene-paired evaluation, but are separate experiments."
            ),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["macro_cross_fitted"], indent=2))


if __name__ == "__main__":
    main()
