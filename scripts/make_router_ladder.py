"""Supplementary figure: matched held-out router comparison as a policy ladder (reads
results/aggregated/router_baselines.json, already produced by evaluate_router_baselines.py;
same numbers as table_router_baselines.tex, no new computation). Writes fig_router_ladder.pdf."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.figstyle import BLUE, ORANGE, INK, GREY, RED, GREEN, apply as _apply_style, style_axis
ROOT = Path(__file__).resolve().parents[1]; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"
_apply_style()

LAB = {
    "always_pad16": "Always box, 16px gap", "always_dual_view": "Always dual view", "always_box6": "Always box, 6px gap",
    "always_text_coord": "Always text coordinates", "always_arrow": "Always arrow", "always_none": "No marker (static baseline)",
    "geometry_only": "Geometry-only threshold", "calibrated": "Calibrated router", "paired_uplift": "Paired-uplift router",
    "oracle": "Per-scene oracle (upper bound)",
}
ORDER = ["always_dual_view", "always_pad16", "always_box6", "always_text_coord", "always_arrow", "always_none",
         "geometry_only", "calibrated", "paired_uplift", "oracle"]

def main():
    R = json.loads((AGG / "router_baselines.json").read_text())["_macro"]
    base = R["always_none"]
    fig, ax = plt.subplots(figsize=(5.1, 2.9)); style_axis(ax, grid_axis="x")
    y = list(range(len(ORDER)))[::-1]
    for yi, k in zip(y, ORDER):
        v = R[k]
        if k == "always_none": col = INK
        elif k == "oracle": col = GREY
        elif k in ("calibrated", "paired_uplift"): col = GREEN
        elif v < base: col = RED
        else: col = BLUE
        lw = 2.4 if k in ("calibrated", "paired_uplift") else 1.4
        ax.plot([base, v], [yi, yi], color=col, lw=lw, zorder=3, solid_capstyle="round")
        ax.plot(v, yi, "o", color=col, ms=6 if k in ("calibrated", "paired_uplift") else 4.5, zorder=4, mec="white", mew=0.6)
        ax.annotate(f"{v:.2f}", (v, yi), xytext=(6 if v >= base else -6, 0), textcoords="offset points",
                    fontsize=6.6, va="center", ha="left" if v >= base else "right", color=col,
                    fontweight="bold" if k in ("calibrated", "paired_uplift") else "normal")
    ax.axvline(base, color=INK, lw=1.0, ls=(0, (3, 2)), zorder=2)
    ax.text(base, len(ORDER) - 0.25, "no marker", ha="center", fontsize=6.4, color=INK, style="italic")
    ax.set_yticks(y); ax.set_yticklabels([LAB[k] for k in ORDER], fontsize=7.2)
    for tick, k in zip(ax.get_yticklabels(), ORDER):
        if k in ("calibrated", "paired_uplift"): tick.set_color(GREEN); tick.set_fontweight("bold")
        elif k == "always_none": tick.set_fontweight("bold")
    ax.set_xlabel("Held-out accuracy, macro over 9 models (%)")
    ax.set_xlim(90, 100)
    ax.set_title("Fixed marker policies mostly underperform;\nonly a calibrated router beats no marker", fontsize=8.6, loc="left", pad=8)
    fig.tight_layout(); fig.savefig(FIG / "fig_router_ladder.pdf"); plt.close(fig)
    print("router ladder:", {k: R[k] for k in ORDER})

if __name__ == "__main__": main()
