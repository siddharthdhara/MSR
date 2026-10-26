"""Cross-fitted evaluation of paired-uplift risk-constrained routing."""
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
OUT = ROOT / "results" / "aggregated" / "risk_constrained_policy.json"


def main() -> None:
    report = {}
    all_deltas = []
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        fold_results = []
        for fold in range(5):
            # Keep folds independent of the deterministic scene-size cycle.
            fold_of = lambda scene: (scene // 5) % 5
            train_scenes = [s for s in by_scene if fold_of(s) != fold]
            test_scenes = [s for s in by_scene if fold_of(s) == fold]
            train = [by_scene[s][a] for s in train_scenes for a in ACTIONS]
            policy = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
            chosen = [by_scene[s][policy.choose(by_scene[s]["NONE"]["decoy_size_px"])] for s in test_scenes]
            selected = sum(r["condition"] != "NONE" for r in chosen)
            fold_results.append(
                {
                    "fold": fold,
                    "accuracy": round(100 * sum(r["outcome"] == "CORRECT" for r in chosen) / len(chosen), 2),
                    "none_accuracy": round(100 * sum(by_scene[s]["NONE"]["outcome"] == "CORRECT" for s in test_scenes) / len(test_scenes), 2),
                    "intervention_rate": round(100 * selected / len(chosen), 2),
                    "selected": dict(
                        (a, sum(r["condition"] == a for r in chosen))
                        for a in ACTIONS
                        if any(r["condition"] == a for r in chosen)
                    ),
                }
            )
            all_deltas.extend(
                [
                    int(
                        by_scene[s][policy.choose(by_scene[s]["NONE"]["decoy_size_px"])][
                            "outcome"
                        ]
                        == "CORRECT"
                    )
                    - int(by_scene[s]["NONE"]["outcome"] == "CORRECT")
                    for s in test_scenes
                ]
            )
        report[path.stem] = {"folds": fold_results}
    deltas = np.asarray(all_deltas, dtype=float)
    rng = np.random.default_rng(20261026)
    bootstrap = np.array(
        [
            rng.choice(deltas, size=len(deltas), replace=True).mean()
            for _ in range(10000)
        ]
    )
    report["_summary"] = {
        "scenes": int(len(deltas)),
        "delta_pp": round(100 * float(deltas.mean()), 2),
        "paired_bootstrap_95_ci_pp": [
            round(100 * float(np.quantile(bootstrap, 0.025)), 2),
            round(100 * float(np.quantile(bootstrap, 0.975)), 2),
        ],
        "positive_delta_fraction": round(float((deltas > 0).mean()), 4),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
