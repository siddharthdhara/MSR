"""Reconstruct and statistically audit routing on standard ADS-Scale."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ads.calibrated_policy import ACTIONS, DEFAULT_ACTION_COSTS, CalibratedPolicy
from ads.risk_constrained_policy import RiskConstrainedPolicy
from scripts.stats_util import mcnemar, holm

DATA = ROOT / "results" / "raw" / "adsscale"
OUT = ROOT / "results" / "aggregated" / "tiny_router_statistics.json"
MANIFEST_DIR = ROOT / "experiments" / "manifests"
FIXED = ("NONE", "BOX6", "ARROW", "TEXT_COORD", "DUAL_VIEW")
SEED = 20261026


def fold(scene: int) -> int:
    return (scene // 5) % 5


def ok(row: dict) -> int:
    return int(row.get("outcome") == "CORRECT")


def bootstrap_ci(values: list[float], *, seed: int = SEED) -> list[float]:
    if not values:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    a = np.asarray(values, dtype=float)
    draws = rng.choice(a, size=(10000, len(a)), replace=True).mean(axis=1)
    return [round(float(np.quantile(draws, q)), 6) for q in (0.025, 0.975)]


def summarize(values: list[int]) -> float:
    return round(100 * sum(values) / len(values), 2)


def choose_lcb(
    rows: list[dict],
    *,
    scope: str,
    safety: float,
    cost_weight: float = 0.01,
) -> dict:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["condition"] == "NONE":
            continue
        key = {
            "global": "all",
            "model": "all",
            "size": str(int(row["decoy_size_px"])),
            "model_size": str(int(row["decoy_size_px"])),
        }[scope]
        # Rows are paired downstream by scene; this dictionary stores action
        # deltas under a composite key.
        grouped[f"{key}|{row['condition']}"].append(
            ok(row) - 0
        )
    none = {
        key: [ok(row) for row in rows if row["condition"] == "NONE"
              and (
                  scope in {"global", "model"}
                  or str(int(row["decoy_size_px"])) == key
              )]
        for key in ({str(int(r["decoy_size_px"])) for r in rows}
                    if scope in {"size", "model_size"} else {"all"})
    }
    # Rebuild paired deltas, preserving the same scene within each group.
    by_scene = defaultdict(dict)
    for row in rows:
        by_scene[int(row["scene"])][row["condition"]] = row
    selected = {}
    keys = sorted(
        {str(int(r["decoy_size_px"])) for r in rows}
        if scope in {"size", "model_size"} else {"all"},
        key=lambda x: int(x) if x != "all" else -1,
    )
    for key in keys:
        scenes = [
            s for s, values in by_scene.items()
            if "NONE" in values
            and (key == "all" or str(int(values["NONE"]["decoy_size_px"])) == key)
        ]
        best, best_score = "NONE", 0.0
        for action in ACTIONS:
            if action == "NONE":
                continue
            deltas = [
                ok(by_scene[s][action]) - ok(by_scene[s]["NONE"])
                for s in scenes
                if action in by_scene[s]
            ]
            if not deltas:
                continue
            lo = float(np.quantile(
                np.random.default_rng(SEED).choice(
                    np.asarray(deltas), size=(4000, len(deltas)), replace=True
                ).mean(axis=1),
                0.025,
            ))
            if lo >= safety:
                score = lo - cost_weight * DEFAULT_ACTION_COSTS[action]
                if score > best_score:
                    best, best_score = action, score
        selected[key] = best
    return selected


def main() -> None:
    report = {
        "protocol": {
            "primary_unit": "scene within model",
            "fold": "fold=(scene//5)%5",
            "bootstrap": "10,000 scene-cluster resamples within model",
            "primary_comparisons": ["model_and_size_vs_NONE", "model_and_size_vs_TEXT_COORD"],
            "secondary_comparisons": ["model_only", "size_only", "global_action", "lcb"],
            "lcb": "paired scene bootstrap 2.5th percentile, safety levels 0, .01, .02, .05",
            "cross_model": "models treated as fixed evaluation systems; macro is an unweighted mean over model-scene rows",
        },
        "models": {},
        "macro": {},
    }
    all_method_values: dict[str, list[int]] = defaultdict(list)
    all_deltas: dict[str, list[float]] = defaultdict(list)
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        by_scene = defaultdict(dict)
        for row in rows:
            if row["condition"] in ACTIONS:
                by_scene[int(row["scene"])][row["condition"]] = row
        scenes = sorted(by_scene)
        required = set(ACTIONS)
        errors = []
        if scenes != list(range(600)):
            errors.append("scene_ids_are_not_0_to_599")
        for scene in scenes:
            if set(by_scene[scene]) != required:
                errors.append(f"missing_actions_scene_{scene}")
            row_ids = [by_scene[scene][a]["row_id"] for a in ACTIONS]
            if len(row_ids) != len(set(row_ids)):
                errors.append(f"duplicate_row_ids_scene_{scene}")
        manifest = [
            {
                "scene": s,
                "fold": fold(s),
                "size": int(by_scene[s]["NONE"]["decoy_size_px"]),
                "paraphrase": by_scene[s]["NONE"].get("paraphrase"),
                "row_ids": {a: by_scene[s][a]["row_id"] for a in ACTIONS},
                "answers": {a: by_scene[s][a].get("answer") for a in ACTIONS},
                "predicates": {a: by_scene[s][a].get("predicate") for a in ACTIONS},
            }
            for s in scenes
        ]
        MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
        (MANIFEST_DIR / f"tiny_router_{path.stem}.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        model = {
            "integrity_errors": errors,
            "folds": {},
            "bins": {},
            "lcb": {},
            "action_agreement": {"same": 0, "total": 0, "matrix": defaultdict(int)},
        }
        model_rows = []
        for f in range(5):
            train_s = [s for s in scenes if fold(s) != f]
            test_s = [s for s in scenes if fold(s) == f]
            train = [by_scene[s][a] for s in train_s for a in ACTIONS]
            point = CalibratedPolicy.fit(train, min_train_gain=0.02)
            uplift = RiskConstrainedPolicy.fit(train, min_uplift=0.02)
            model_action = max(
                (a for a in ACTIONS if a != "NONE"),
                key=lambda a: (
                    sum(ok(by_scene[s][a]) for s in train_s)
                    / len(train_s),
                    -ACTIONS.index(a),
                ),
            )
            size_action = {}
            for size in sorted({int(by_scene[s]["NONE"]["decoy_size_px"]) for s in train_s}):
                eligible = [s for s in train_s if int(by_scene[s]["NONE"]["decoy_size_px"]) == size]
                size_action[size] = max(
                    (a for a in ACTIONS if a != "NONE"),
                    key=lambda a: sum(ok(by_scene[s][a]) for s in eligible) / len(eligible),
                )
            global_action = max(
                (a for a in ACTIONS if a != "NONE"),
                key=lambda a: sum(ok(by_scene[s][a]) for s in train_s) / len(train_s),
            )
            choices = {
                "NONE": lambda s: "NONE",
                "always_text_coord": lambda s: "TEXT_COORD",
                "global_action": lambda s: global_action,
                "model_only": lambda s: model_action,
                "size_only": lambda s: size_action[int(by_scene[s]["NONE"]["decoy_size_px"])],
                "model_and_size": lambda s: point.choose(int(by_scene[s]["NONE"]["decoy_size_px"])),
                "cost_adjusted_model_and_size": lambda s: CalibratedPolicy.fit(
                    train, min_train_gain=0.02, cost_weight=0.01
                ).choose(int(by_scene[s]["NONE"]["decoy_size_px"])),
                "paired_uplift": lambda s: uplift.choose(int(by_scene[s]["NONE"]["decoy_size_px"])),
                "oracle": lambda s: max(ACTIONS, key=lambda a: ok(by_scene[s][a])),
            }
            fold_report = {}
            for name, choose in choices.items():
                values = [ok(by_scene[s][choose(s)]) for s in test_s]
                fold_report[name] = {
                    "accuracy": summarize(values),
                    "intervention_rate": round(
                        100 * sum(choose(s) != "NONE" for s in test_s) / len(test_s), 2
                    ),
                }
                all_method_values[name].extend(values)
            model_rows.extend(
                (s, {name: ok(by_scene[s][choose(s)]) for name, choose in choices.items()})
                for s in test_s
            )
            model["folds"][str(f)] = {
                "train_scenes": len(train_s),
                "test_scenes": len(test_s),
                "actions": {
                    "global": global_action,
                    "model_only": model_action,
                    "size_only": size_action,
                    "model_and_size": point.result.action_by_size,
                    "paired_uplift": uplift.result.action_by_size,
                },
                "metrics": fold_report,
            }
            point_actions = point.result.action_by_size
            uplift_actions = uplift.result.action_by_size
            for size in sorted(set(point_actions) | set(uplift_actions)):
                a = point_actions.get(size, "NONE")
                b = uplift_actions.get(size, "NONE")
                model["action_agreement"]["same"] += int(a == b)
                model["action_agreement"]["total"] += 1
                model["action_agreement"]["matrix"][f"{a}->{b}"] += 1
        base = np.asarray([row[1]["NONE"] for row in model_rows], dtype=bool)
        model["comparisons"] = {}
        for name in ("model_only", "size_only", "model_and_size", "cost_adjusted_model_and_size", "paired_uplift", "oracle"):
            arr = np.asarray([row[1][name] for row in model_rows], dtype=bool)
            oa, ob, p = mcnemar(arr, base)
            delta = arr.astype(float) - base.astype(float)
            model["comparisons"][name] = {
                "accuracy": summarize(arr.astype(int).tolist()),
                "delta_vs_none_pp": round(100 * float(delta.mean()), 2),
                "bootstrap_ci_delta_pp": [round(100 * x, 2) for x in bootstrap_ci(delta.tolist())],
                "only_policy": oa,
                "only_none": ob,
                "mcnemar_p": p,
            }
            all_deltas[name].extend(delta.tolist())
        for size in sorted({int(by_scene[s]["NONE"]["decoy_size_px"]) for s in scenes}):
            subset = [row for row in model_rows if int(by_scene[row[0]]["NONE"]["decoy_size_px"]) == size]
            model["bins"][str(size)] = {}
            for name in ("NONE", "always_text_coord", "model_and_size", "paired_uplift", "oracle"):
                vals = [row[1][name] for row in subset]
                model["bins"][str(size)][name] = summarize(vals)
        for safety in (0.0, 0.01, 0.02, 0.05):
            chosen_by_fold = []
            for f in range(5):
                train_s = [s for s in scenes if fold(s) != f]
                test_s = [s for s in scenes if fold(s) == f]
                train = [by_scene[s][a] for s in train_s for a in ACTIONS]
                policy = choose_lcb(train, scope="model_size", safety=safety)
                chosen_by_fold.extend(
                    (s, policy.get(str(int(by_scene[s]["NONE"]["decoy_size_px"])), "NONE"))
                    for s in test_s
                )
            vals = [ok(by_scene[s][a]) for s, a in chosen_by_fold]
            base_vals = [ok(by_scene[s]["NONE"]) for s, _ in chosen_by_fold]
            model["lcb"][str(safety)] = {
                "accuracy": summarize(vals),
                "delta_vs_none_pp": round(100 * (sum(vals) - sum(base_vals)) / len(vals), 2),
                "intervention_rate": round(100 * sum(a != "NONE" for _, a in chosen_by_fold) / len(vals), 2),
            }
        model["action_agreement"]["agreement_rate"] = round(
            model["action_agreement"]["same"] / model["action_agreement"]["total"], 4
        )
        model["action_agreement"]["matrix"] = dict(model["action_agreement"]["matrix"])
        report["models"][path.stem] = model

    for name, values in all_method_values.items():
        report["macro"][name] = summarize(values)
    report["macro_comparisons"] = {}
    base = np.asarray(all_method_values["NONE"], dtype=bool)
    for name, values in all_method_values.items():
        if name == "NONE":
            continue
        arr = np.asarray(values, dtype=bool)
        delta = arr.astype(float) - base.astype(float)
        oa, ob, p = mcnemar(arr, base)
        report["macro_comparisons"][name] = {
            "accuracy": summarize(arr.astype(int).tolist()),
            "delta_vs_none_pp": round(100 * float(delta.mean()), 2),
            "bootstrap_ci_delta_pp": [round(100 * x, 2) for x in bootstrap_ci(delta.tolist())],
            "only_policy": oa,
            "only_none": ob,
            "mcnemar_p": p,
        }
    report["macro_comparisons_holm"] = holm(
        {k: v["mcnemar_p"] for k, v in report["macro_comparisons"].items()}
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["macro"], indent=2))


if __name__ == "__main__":
    main()
