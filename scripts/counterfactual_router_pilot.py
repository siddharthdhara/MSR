"""Small pilot for confidence-aware counterfactual routing.

This pilot is intentionally separate from the published marker conditions.
It measures the extra-call policy before scaling to a full experiment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ads.counterfactual_router import CounterfactualRouter, Evidence
from ads.scene_graph.random_scenes import make
from ads.scene_graph.render_variants import render_v
from ads.scene_graph.generator import COLOR_RGB
from scripts.marker_study import arrow, box, score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preferred-action", choices=["BOX6", "ARROW"], default=None)
    args = parser.parse_args()

    from ads.models import vlm_zoo as zoo

    zoo.load(args.model)
    router = CounterfactualRouter(preferred_action=args.preferred_action)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for seed in range(args.n):
            case = make(seed, [16, 32, 48, 64, 80])
            scene = case["scene"]
            target = scene.objects[-1]
            bbox = target.bbox()
            image = render_v(
                scene,
                COLOR_RGB["yellow"],
                texture_seed=seed if case["textured"] else None,
            )
            target_cells = min(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 28.0
            baseline_answer, baseline_conf, _ = zoo.ask_conf(image, case["question"])
            baseline = Evidence(
                answer=baseline_answer,
                confidence=baseline_conf,
                action="NONE",
                target_cells=target_cells,
            )
            if router.should_probe(baseline):
                initial = router.initial_route(
                    target_cells=target_cells,
                    marker_distance_cells=32 / 28.0,
                )
                if initial.action == "TEXT_COORD":
                    alternate_image = image
                    alternate_question = (
                        f"{case['question']} The target is near pixel "
                        f"({(bbox[0] + bbox[2]) / 2:.0f}, {(bbox[1] + bbox[3]) / 2:.0f})."
                    )
                elif initial.action == "ARROW":
                    alternate_image = arrow(image, bbox)
                    alternate_question = case["question"] + " I have marked 1 object with a magenta marker."
                else:
                    alternate_image = box(image, bbox, 6)
                    alternate_question = case["question"] + " I have marked 1 object with a magenta marker."
                alternate_answer, alternate_conf, _ = zoo.ask_conf(
                    alternate_image, alternate_question
                )
                alternate = Evidence(
                    answer=alternate_answer,
                    confidence=alternate_conf,
                    action=initial.action,
                    target_cells=target_cells,
                )
                decision = router.finalize(baseline, alternate)
                calls = 2
            else:
                decision = router.finalize(baseline, None)
                calls = 1
            handle.write(
                json.dumps(
                    {
                        "seed": seed,
                        "model": args.model,
                        "baseline": baseline_answer,
                        "baseline_confidence": baseline_conf,
                        "decision": decision.action,
                        "answer": decision.answer,
                        "gold": "yellow",
                        "correct": score(decision.answer or "", case["before"]) == "CORRECT",
                        "baseline_correct": score(baseline_answer, case["before"]) == "CORRECT",
                        "risk": decision.risk,
                        "reason": decision.reason,
                        "calls": calls,
                    }
                )
                + "\n"
            )
            handle.flush()
            print(args.model, seed, decision.action, calls, flush=True)


if __name__ == "__main__":
    main()
