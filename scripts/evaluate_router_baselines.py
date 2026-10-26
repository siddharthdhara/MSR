"""Matched held-out comparison of fixed, calibrated, and oracle routers."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.calibrated_policy import ACTIONS, CalibratedPolicy
from ads.risk_constrained_policy import RiskConstrainedPolicy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "raw" / "adsscale_large"
OUT = ROOT / "results" / "aggregated" / "router_baselines.json"


def correct(row):
    return int(row["outcome"] == "CORRECT")


def main():
    report = {}
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        train_scenes = [s for s in by_scene if s % 2 == 0]
        test_scenes = [s for s in by_scene if s % 2 == 1]
        train = [by_scene[s][a] for s in train_scenes for a in ACTIONS]
        point = CalibratedPolicy.fit(train, min_train_gain=0.02, cost_weight=0.01)
        uplift = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
        actions = ["NONE", "BOX6", "ARROW", "TEXT_COORD", "PAD16", "DUAL_VIEW"]
        scores = {}
        for action in actions:
            values = [correct(by_scene[s][action]) for s in test_scenes]
            scores[f"always_{action.lower()}"] = round(100 * sum(values) / len(values), 2)
        policies = {
            "calibrated": lambda s: point.choose(int(by_scene[s]["NONE"]["decoy_size_px"])),
            "paired_uplift": lambda s: uplift.choose(int(by_scene[s]["NONE"]["decoy_size_px"])),
            "geometry_only": lambda s: (
                "BOX6"
                if int(by_scene[s]["NONE"]["decoy_size_px"]) >= 32
                else "NONE"
            ),
            "oracle": lambda s: max(
                ACTIONS,
                key=lambda a: correct(by_scene[s][a]),
            ),
        }
        for name, choose in policies.items():
            values = [correct(by_scene[s][choose(s)]) for s in test_scenes]
            scores[name] = round(100 * sum(values) / len(values), 2)
        scores["n_test_scenes"] = len(test_scenes)
        report[path.stem] = scores
    report["_macro"] = {
        key: round(
            sum(value[key] for value in report.values()) / len(report), 2
        )
        for key in next(iter(report.values()))
        if key != "n_test_scenes"
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["_macro"], indent=2))


if __name__ == "__main__":
    main()
