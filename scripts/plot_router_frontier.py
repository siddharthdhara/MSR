"""Render the risk-coverage frontier used in the supplementary material."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "aggregated" / "risk_coverage.json"
OUT = ROOT / "paper" / "figures" / "fig_router_risk_coverage.pdf"


def main() -> None:
    report = json.loads(DATA.read_text())["_macro"]
    margins = [float(k) for k in report]
    points = [report[str(m)] for m in margins]
    x = [p["intervention_rate"] for p in points]
    y = [p["delta_pp"] for p in points]
    low = [p["ci95_pp"][0] for p in points]
    high = [p["ci95_pp"][1] for p in points]
    fig, ax = plt.subplots(figsize=(3.25, 2.35))
    ax.plot(x, y, marker="o", color="#2166ac", linewidth=1.5)
    ax.fill_between(x, low, high, color="#67a9cf", alpha=0.25, linewidth=0)
    for margin, xi, yi in zip(margins, x, y):
        ax.annotate(f"$\\delta={margin:g}$", (xi, yi), xytext=(3, 4),
                    textcoords="offset points", fontsize=7)
    ax.axhline(0, color="0.35", linewidth=0.7)
    ax.set_xlabel("Intervention rate (%)")
    ax.set_ylabel("Accuracy gain (pp)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
