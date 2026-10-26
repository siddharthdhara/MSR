"""Deterministic integrity checks for the project's primary result files."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "raw" / "adsscale_large"
REQUIRED = {"NONE", "BOX6", "PAD16", "PAD32", "ARROW", "TEXT_COORD", "DUAL_VIEW"}


def main() -> int:
    errors: list[str] = []
    summary = []
    for path in sorted(DATA.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open() if line.strip()]
        ids = [row.get("row_id") for row in rows]
        if len(ids) != len(set(ids)):
            errors.append(f"{path}: duplicate row_id")
        by_scene: dict[int, dict[str, dict]] = defaultdict(dict)
        for row in rows:
            by_scene[int(row["scene"])][row["condition"]] = row
        if len(by_scene) != 600:
            errors.append(f"{path}: expected 600 scenes, found {len(by_scene)}")
        missing = {
            scene: REQUIRED - set(conditions)
            for scene, conditions in by_scene.items()
            if REQUIRED - set(conditions)
        }
        if missing:
            errors.append(f"{path}: missing required conditions in {len(missing)} scenes")
        sizes = Counter(
            int(conditions["NONE"]["decoy_size_px"])
            for conditions in by_scene.values()
            if "NONE" in conditions
        )
        summary.append(
            {
                "model": path.stem,
                "rows": len(rows),
                "scenes": len(by_scene),
                "size_distribution": dict(sorted(sizes.items())),
                "none_accuracy": round(
                    100
                    * sum(
                        conditions["NONE"]["outcome"] == "CORRECT"
                        for conditions in by_scene.values()
                    )
                    / len(by_scene),
                    2,
                ),
            }
        )
    print(json.dumps({"ok": not errors, "errors": errors, "models": summary}, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
