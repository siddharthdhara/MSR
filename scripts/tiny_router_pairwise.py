"""Paired clustered comparisons among tiny-object routing policies."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.calibrated_policy import ACTIONS, CalibratedPolicy
from scripts.stats_util import mcnemar, holm

DATA = ROOT / "results" / "raw" / "adsscale"
OUT = ROOT / "results" / "aggregated" / "tiny_router_pairwise.json"
SEED = 20261026


def fold(scene: int) -> int:
    return (scene // 5) % 5


def correct(row: dict) -> int:
    return int(row.get("outcome") == "CORRECT")


def bootstrap(values: list[float], rng: np.random.Generator) -> list[float]:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return [float("nan"), float("nan")]
    draws = rng.choice(a, size=(10000, len(a)), replace=True).mean(axis=1)
    return [round(100 * float(np.quantile(draws, q)), 2) for q in (0.025, 0.975)]


def compare(a: list[int], b: list[int], rng: np.random.Generator) -> dict:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    only_a, only_b, p = mcnemar(np.asarray(a, dtype=bool), np.asarray(b, dtype=bool))
    return {
        "delta_pp": round(100 * float(delta.mean()), 2),
        "clustered_bootstrap_95_ci_pp": bootstrap(delta.tolist(), rng),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_exact_p": None if p != p else p,
        "n_model_scene": len(delta),
    }


def compare_clustered(
    pairs: list[tuple[int, int, int]], rng: np.random.Generator
) -> dict:
    """Compare paired outcomes after averaging differences within scene."""
    by_scene = defaultdict(list)
    only_a = only_b = 0
    for scene, a, b in pairs:
        by_scene[scene].append((a, b))
        only_a += int(a and not b)
        only_b += int(b and not a)
    deltas = [
        float(np.mean([a - b for a, b in values]))
        for values in by_scene.values()
    ]
    rng_boot = np.random.default_rng(SEED + len(by_scene))
    draws = rng_boot.choice(
        np.asarray(deltas), size=(10000, len(deltas)), replace=True
    ).mean(axis=1)
    # Exact McNemar is reported on the paired model-scene records; the
    # interval is clustered at the shared scene level.
    p = mcnemar(
        np.asarray([a for _, a, _ in pairs], dtype=bool),
        np.asarray([b for _, _, b in pairs], dtype=bool),
    )[2]
    return {
        "delta_pp": round(100 * float(np.mean(deltas)), 2),
        "clustered_bootstrap_95_ci_pp": [
            round(100 * float(np.quantile(draws, q)), 2)
            for q in (0.025, 0.975)
        ],
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_exact_p": None if p != p else p,
        "n_model_scene": len(pairs),
        "n_scene_clusters": len(deltas),
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    model_rows: dict[str, list[dict]] = {}
    per_model = {}
    per_size = defaultdict(lambda: defaultdict(list))
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        out = []
        for f in range(5):
            train_s = [s for s in by_scene if fold(s) != f]
            test_s = [s for s in by_scene if fold(s) == f]
            train = [by_scene[s][a] for s in train_s for a in ACTIONS]
            point = CalibratedPolicy.fit(train, min_train_gain=0.02)
            size_action = {}
            for size in sorted({int(by_scene[s]["NONE"]["decoy_size_px"]) for s in train_s}):
                eligible = [s for s in train_s if int(by_scene[s]["NONE"]["decoy_size_px"]) == size]
                size_action[size] = max(
                    (a for a in ACTIONS if a != "NONE"),
                    key=lambda a: sum(correct(by_scene[s][a]) for s in eligible) / len(eligible),
                )
            model_action = max(
                (a for a in ACTIONS if a != "NONE"),
                key=lambda a: sum(correct(by_scene[s][a]) for s in train_s) / len(train_s),
            )
            for s in test_s:
                size = int(by_scene[s]["NONE"]["decoy_size_px"])
                actions = {
                    "model_and_size": point.choose(size),
                    "size_only": size_action[size],
                    "model_only": model_action,
                }
                record = {
                    "scene": s,
                    "fold": f,
                    "size": size,
                    "actions": actions,
                    "correct": {
                        name: correct(by_scene[s][action])
                        for name, action in actions.items()
                    },
                }
                out.append(record)
                for name, value in record["correct"].items():
                    per_size[size][name].append((s, value))
        model_rows[path.stem] = out
        per_model[path.stem] = {}
        for a, b in (
            ("model_and_size", "size_only"),
            ("model_and_size", "model_only"),
            ("model_only", "size_only"),
        ):
            av = [r["correct"][a] for r in out]
            bv = [r["correct"][b] for r in out]
            per_model[path.stem][f"{a}_vs_{b}"] = compare(av, bv, rng)

    pooled = {}
    for a, b in (
        ("model_and_size", "size_only"),
        ("model_and_size", "model_only"),
        ("model_only", "size_only"),
    ):
        pairs = [
            (r["scene"], r["correct"][a], r["correct"][b])
            for rows in model_rows.values()
            for r in rows
        ]
        pooled[f"{a}_vs_{b}"] = compare_clustered(pairs, rng)

    by_size = {}
    for size, values in sorted(per_size.items()):
        by_size[str(size)] = {}
        for a, b in (
            ("model_and_size", "size_only"),
            ("model_and_size", "model_only"),
            ("model_only", "size_only"),
        ):
            by_size[str(size)][f"{a}_vs_{b}"] = compare_clustered(
                [
                    (scene, av, bv)
                    for (scene, av), (_, bv) in zip(values[a], values[b])
                ],
                rng,
            )
    report = {
        "protocol": {
            "fold": "fold=(scene//5)%5",
            "unit": "scene within fixed model",
            "bootstrap": (
                "10,000 resamples of 600 shared scene clusters; each cluster "
                "averages the nine fixed-model paired differences"
            ),
            "models_fixed": True,
            "policy_fitting": "each policy fitted on four folds and evaluated on the fifth",
            "paraphrase_grouping": "all conditions for each scene remain together",
        },
        "pooled": pooled,
        "per_model": per_model,
        "per_size": by_size,
        "holm_secondary_p": holm(
            {name: result["mcnemar_exact_p"] for name, result in pooled.items()}
        ),
    }
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(pooled, indent=2))


if __name__ == "__main__":
    main()
