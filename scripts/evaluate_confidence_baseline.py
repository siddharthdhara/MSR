"""Confidence-only adaptive baseline on the pre-existing A13/A24 ablation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "raw" / "ablations"
OUT = ROOT / "results" / "aggregated" / "confidence_baseline.json"
VARIANTS = ("NONE", "BOX", "ARROW")


def main() -> None:
    report = {}
    for path in sorted(DATA.glob("A13_A24_*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_case = defaultdict(dict)
        for row in rows:
            if row["variant"] in VARIANTS:
                by_case[row["case"]][row["variant"]] = row
        cases = sorted(by_case)
        results = {}
        for threshold in (0.2, 0.4, 0.6, 0.8):
            deltas = []
            used = 0
            for fold in range(5):
                train = [c for i, c in enumerate(cases) if i % 5 != fold]
                test = [c for i, c in enumerate(cases) if i % 5 == fold]
                intervention = max(
                    ("BOX", "ARROW"),
                    key=lambda action: sum(
                        by_case[c][action]["outcome"] == "CORRECT" for c in train
                    ),
                )
                for case in test:
                    base = by_case[case]["NONE"]
                    action = intervention if float(base["conf"]) < threshold else "NONE"
                    used += action != "NONE"
                    deltas.append(
                        int(by_case[case][action]["outcome"] == "CORRECT")
                        - int(base["outcome"] == "CORRECT")
                    )
            results[str(threshold)] = {
                "delta_pp": round(100 * sum(deltas) / len(deltas), 2),
                "intervention_rate": round(100 * used / len(deltas), 2),
            }
        report[path.stem] = results
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
