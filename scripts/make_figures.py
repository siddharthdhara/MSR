"""Generate vector PDF figures from results/aggregated/*.json (TASK_LIST
sec.13: "Generate figures as vector PDF/SVG... never redistribute font
files"). Run after scripts/aggregate.py. Uses matplotlib's default fonts
(no embedded custom font files).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AGG = ROOT / "results" / "aggregated"
FIGDIR = ROOT / "paper" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

# Palette: colorblind-safe, consistent across figures.
C_UNGROUNDED = "#1b6ca8"
C_GROUNDED = "#d9534f"
C_NEUTRAL = "#6c757d"


def fig_sam3_boundary():
    data = json.loads((AGG / "table_sam3_boundary.json").read_text())
    rows = data["raw_rows"]
    sizes = sorted(set(r["decoy_size_px"] for r in rows))
    contrasts = sorted(set(r["contrast_t"] for r in rows))
    grid = np.full((len(sizes), len(contrasts)), np.nan)
    for r in rows:
        i = sizes.index(r["decoy_size_px"])
        j = contrasts.index(r["contrast_t"])
        grid[i, j] = r["score"]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    im = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(len(contrasts)))
    ax.set_xticklabels([f"{c:.1f}" for c in contrasts])
    ax.set_yticks(range(len(sizes)))
    ax.set_yticklabels([str(s) for s in sizes])
    ax.set_xlabel("Decoy contrast $t$ (0 = background-identical, 1 = full contrast)")
    ax.set_ylabel("Decoy size (px)")
    ax.set_title("SAM3 detection score across decoy size $\\times$ contrast")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("SAM3 detection score")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_sam3_boundary.pdf")
    plt.close(fig)


def fig_grounding_crossmodel():
    data = json.loads((AGG / "table_grounding_crossmodel.json").read_text())
    models = list(data.keys())
    conditions = ["overall", "high_contrast", "low_contrast"]
    labels = ["Overall", "High-contrast", "Low-contrast"]

    fig, axes = plt.subplots(1, len(models), figsize=(8.5, 3.2), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        ungrounded = [data[model][c]["ungrounded_rate"] for c in conditions]
        grounded = [data[model][c]["grounded_rate"] for c in conditions]
        x = np.arange(len(conditions))
        w = 0.35
        ax.bar(x - w / 2, ungrounded, w, label="Ungrounded", color=C_UNGROUNDED)
        ax.bar(x + w / 2, grounded, w, label="Grounded (SAM3 marks)", color=C_GROUNDED)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_title(model, fontsize=10)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Correct rate")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Grounding with correct SAM3 detections: ungrounded vs. grounded accuracy")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_grounding_crossmodel.pdf")
    plt.close(fig)


def fig_mark_style():
    data = json.loads((AGG / "table_mark_style.json").read_text())
    rows = data["rows"]
    styles = [r["style"] for r in rows]
    rates = [r["rate"] for r in rows]
    cis = [r["ci"] for r in rows]
    errs = [[rates[i] - cis[i][0] for i in range(len(rows))],
            [cis[i][1] - rates[i] for i in range(len(rows))]]

    colors = [C_NEUTRAL, C_GROUNDED, C_GROUNDED, C_GROUNDED, C_UNGROUNDED]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(styles))
    ax.bar(x, rates, yerr=errs, color=colors, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(styles, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Correct rate (high-contrast cases)")
    ax.set_ylim(0, 1.0)
    ax.axhline(rates[0], color=C_NEUTRAL, linestyle="--", linewidth=1, alpha=0.6)
    ax.set_title("Marker style ablation: overlap vs. non-overlapping pointer")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_mark_style.pdf")
    plt.close(fig)


def fig_mark_density():
    data = json.loads((AGG / "table_mark_density.json").read_text())
    rows = data["rows"]
    conds = [r["condition"] for r in rows]
    rates = [r["rate"] for r in rows]
    cis = [r["ci"] for r in rows]
    errs = [[rates[i] - cis[i][0] for i in range(len(rows))],
            [cis[i][1] - rates[i] for i in range(len(rows))]]

    fig, ax = plt.subplots(figsize=(5, 3.2))
    x = np.arange(len(conds))
    ax.bar(x, rates, yerr=errs, color=[C_NEUTRAL, C_GROUNDED, C_GROUNDED, C_GROUNDED], capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=15, fontsize=8)
    ax.set_ylabel("Correct rate (high-contrast cases)")
    ax.set_ylim(0, 1.0)
    ax.set_title("Which objects are marked matters less than whether any are")
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_mark_density.pdf")
    plt.close(fig)


def main():
    fig_sam3_boundary()
    fig_grounding_crossmodel()
    fig_mark_style()
    fig_mark_density()
    print("Wrote figures to", FIGDIR)
    for p in sorted(FIGDIR.glob("*.pdf")):
        print(" ", p)


if __name__ == "__main__":
    main()
