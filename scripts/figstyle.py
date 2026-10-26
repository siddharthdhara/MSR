"""Shared CVPR-figure style: fonts, palette, and small helpers. Import and call `apply()` once per
script before building figures. Keeps every figure visually consistent and readable at print size
(camera-ready two-column figures are routinely viewed at ~60% of a screen window)."""
from __future__ import annotations
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, VIOLET, INK, GRID, GREY, YEL, PINK, RED, GREEN = (
    "#2166ac", "#e2702a", "#1f9e74", "#6a51a3", "#1a1a1a", "#d8d7d2", "#8b8a84", "#d9a400", "#e377a2", "#d6392b", "#1a7a3c",
)
HILITE = RED  # reserve for the paper's headline comparison / "ours" series

def apply(base=8.3):
    plt.rcParams.update({
        "font.size": base,
        "axes.titlesize": base + 0.7,
        "axes.labelsize": base,
        "xtick.labelsize": base - 0.8,
        "ytick.labelsize": base - 0.8,
        "legend.fontsize": base - 1.3,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold",
        "grid.color": GRID, "grid.linewidth": 0.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.pad_inches": 0.02,
    })

def style_axis(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_linewidth(0.7)

def legend(ax, **kw):
    kw.setdefault("frameon", False)
    return ax.legend(**kw)
