"""Risk-coverage frontier for the cross-fitted paired-uplift router."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.calibrated_policy import ACTIONS
from ads.risk_constrained_policy import RiskConstrainedPolicy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "raw" / "adsscale_large"
OUT = ROOT / "results" / "aggregated" / "risk_coverage.json"
FOLD_OF = lambda scene: (scene // 5) % 5


def main() -> None:
    report = {}
    all_points = defaultdict(list)
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        model_points = {}
        for margin in (0.0, 0.01, 0.02, 0.05, 0.10):
            deltas, selected = [], 0
            for fold in range(5):
                train_scenes = [s for s in by_scene if FOLD_OF(s) != fold]
                test_scenes = [s for s in by_scene if FOLD_OF(s) == fold]
                train = [by_scene[s][a] for s in train_scenes for a in ACTIONS]
                policy = RiskConstrainedPolicy.fit(train, min_uplift=margin)
                for scene in test_scenes:
                    none = by_scene[scene]["NONE"]
                    action = policy.choose(none["decoy_size_px"])
                    selected_row = by_scene[scene][action]
                    selected += action != "NONE"
                    deltas.append(
                        int(selected_row["outcome"] == "CORRECT")
                        - int(none["outcome"] == "CORRECT")
                    )
            values = np.asarray(deltas, dtype=float)
            rng = np.random.default_rng(20261026 + int(margin * 1000))
            boot = np.asarray(
                [
                    rng.choice(values, len(values), replace=True).mean()
                    for _ in range(5000)
                ]
            )
            point = {
                "margin": margin,
                "delta_pp": round(100 * float(values.mean()), 2),
                "ci95_pp": [
                    round(100 * float(np.quantile(boot, 0.025)), 2),
                    round(100 * float(np.quantile(boot, 0.975)), 2),
                ],
                "intervention_rate": round(100 * selected / len(values), 2),
            }
            model_points[str(margin)] = point
            all_points[str(margin)].append(point)
        report[path.stem] = model_points
    report["_macro"] = {
        margin: {
            "delta_pp": round(float(np.mean([x["delta_pp"] for x in points])), 2),
            "intervention_rate": round(
                float(np.mean([x["intervention_rate"] for x in points])), 2
            ),
            "ci95_pp": [
                round(float(np.mean([x["ci95_pp"][0] for x in points])), 2),
                round(float(np.mean([x["ci95_pp"][1] for x in points])), 2),
            ],
        }
        for margin, points in all_points.items()
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
