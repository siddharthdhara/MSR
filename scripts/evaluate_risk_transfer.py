"""Transfer the paired-uplift router to real-image datasets without relabeling."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.calibrated_policy import ACTIONS
from ads.risk_constrained_policy import RiskConstrainedPolicy

ROOT = Path(__file__).resolve().parents[1]
ADS = ROOT / "results" / "raw" / "adsscale_large"
REAL = ROOT / "results" / "raw" / "realworld"
OUT = ROOT / "results" / "aggregated" / "risk_transfer.json"
SIZES = (16, 32, 48, 64, 80)
ACTION_MAP = {
    "NONE": "NONE",
    "BOX6": "BOX_GAP",
    "PAD16": "BOX_2CELL",
    "PAD32": "BOX_2CELL",
    "ARROW": "ARROW",
    "TEXT_COORD": "TEXT_COORD",
    "DUAL_VIEW": "DUAL_VIEW",
}


def target_bin(row: dict) -> int:
    half_width = (
        float(row["target_min_side_px"])
        / float(row["image_long_side"])
        * 512.0
        / 2.0
    )
    return min(SIZES, key=lambda size: abs(size - half_width))


def main() -> None:
    report = {}
    for path in sorted(ADS.glob("*.jsonl")):
        model = path.stem
        ads_rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in ads_rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        train = [
            by_scene[scene][action]
            for scene in by_scene
            if scene % 2 == 0
            for action in ACTIONS
        ]
        policy = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
        report[model] = {"lookup": policy.result.action_by_size, "datasets": {}}
        for dataset_path in sorted(REAL.glob("*/*.jsonl")):
            if dataset_path.stem != model:
                continue
            rows = [json.loads(line) for line in dataset_path.open() if line.strip()]
            by_qid = defaultdict(dict)
            for row in rows:
                by_qid[row["qid"]][row["condition"]] = row
            policy_correct = []
            none_correct = []
            selected = defaultdict(int)
            for conditions in by_qid.values():
                reference = conditions["NONE"]
                action = policy.choose(target_bin(reference))
                real_action = ACTION_MAP[action]
                if real_action not in conditions:
                    real_action = "NONE"
                selected[real_action] += 1
                policy_correct.append(int(conditions[real_action]["correct"]))
                none_correct.append(int(reference["correct"]))
            report[model]["datasets"][dataset_path.parent.name] = {
                "questions": len(policy_correct),
                "selected": dict(selected),
                "policy_accuracy": round(100 * sum(policy_correct) / len(policy_correct), 2),
                "none_accuracy": round(100 * sum(none_correct) / len(none_correct), 2),
                "delta_pp": round(
                    100 * (sum(policy_correct) - sum(none_correct)) / len(policy_correct),
                    2,
                ),
            }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
