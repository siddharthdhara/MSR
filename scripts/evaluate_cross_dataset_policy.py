"""Transfer the ADS-Scale calibrated policy to existing real-image results.

No real-image labels are used to choose actions. The learned half-width bins
and action choices come only from the large-target ADS-Scale calibration split.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADS = ROOT / "results" / "raw" / "adsscale_large"
REAL = ROOT / "results" / "raw" / "realworld"
OUT = ROOT / "results" / "aggregated" / "cross_dataset_policy.json"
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
COST = {
    "NONE": 0.0,
    "BOX6": 1.0,
    "PAD16": 1.0,
    "PAD32": 1.0,
    "ARROW": 1.0,
    "TEXT_COORD": 0.5,
    "DUAL_VIEW": 2.0,
}


def fit_lookup(path: Path) -> dict[int, str]:
    rows = [json.loads(line) for line in path.open() if line.strip()]
    by_scene = defaultdict(dict)
    for row in rows:
        if row["condition"] in ACTION_MAP:
            by_scene[int(row["scene"])][row["condition"]] = row
    lookup = {}
    actions = tuple(ACTION_MAP)
    for size in SIZES:
        train = [
            s for s in by_scene
            if s % 2 == 0 and int(by_scene[s]["NONE"]["decoy_size_px"]) == size
        ]
        scores = {
            action: sum(by_scene[s][action]["outcome"] == "CORRECT" for s in train)
            for action in actions
        }
        best = max(
            actions,
            key=lambda action: (
                scores[action] / len(train) - 0.01 * COST[action],
                -actions.index(action),
            ),
        )
        none_rate = scores["NONE"] / len(train)
        best_rate = scores[best] / len(train) - 0.01 * COST[best]
        lookup[size] = best if best_rate >= none_rate + 0.02 else "NONE"
    return lookup


def target_bin(row: dict) -> int:
    normalized_min_side = (
        float(row["target_min_side_px"]) / float(row["image_long_side"]) * 512.0
    )
    half_width = normalized_min_side / 2.0
    return min(SIZES, key=lambda size: abs(size - half_width))


def main() -> None:
    report = {}
    all_deltas = []
    transfer_questions = 0
    for model_path in sorted(ADS.glob("*.jsonl")):
        model = model_path.stem
        lookup = fit_lookup(model_path)
        report[model] = {"lookup": lookup, "datasets": {}}
        for dataset_path in sorted(REAL.glob("*/*.jsonl")):
            if dataset_path.stem != model:
                continue
            dataset = dataset_path.parent.name
            rows = [json.loads(line) for line in dataset_path.open() if line.strip()]
            by_qid = defaultdict(dict)
            for row in rows:
                by_qid[row["qid"]][row["condition"]] = row
            policy_correct = []
            none_correct = []
            selected = defaultdict(int)
            for qid, conditions in by_qid.items():
                reference = conditions["NONE"]
                action = lookup[target_bin(reference)]
                real_action = ACTION_MAP[action]
                if real_action not in conditions:
                    real_action = "NONE"
                selected[real_action] += 1
                policy_correct.append(int(conditions[real_action]["correct"]))
                none_correct.append(int(reference["correct"]))
                all_deltas.append(
                    int(conditions[real_action]["correct"]) - int(reference["correct"])
                )
            report[model]["datasets"][dataset] = {
                "questions": len(policy_correct),
                "selected": dict(selected),
                "policy_accuracy": round(100 * sum(policy_correct) / len(policy_correct), 2),
                "none_accuracy": round(100 * sum(none_correct) / len(none_correct), 2),
                "delta_pp": round(
                    100 * (sum(policy_correct) - sum(none_correct)) / len(policy_correct), 2
                ),
            }
            transfer_questions += len(policy_correct)
    report["_summary"] = {
        "evaluations": sum(len(v["datasets"]) for k, v in report.items() if k != "_summary"),
        "questions": transfer_questions,
        "macro_delta_pp": round(100 * sum(all_deltas) / len(all_deltas), 2) if all_deltas else 0.0,
        "positive_question_fraction": round(
            100 * sum(x > 0 for x in all_deltas) / len(all_deltas), 2
        ) if all_deltas else 0.0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for model, result in report.items():
        if model == "_summary":
            continue
        for dataset, values in result["datasets"].items():
            print(model, dataset, values)
    print("_summary", report["_summary"])


if __name__ == "__main__":
    main()
