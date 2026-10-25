"""Qualitative comparison grid: the same 4-px-decoy scenes, answers of published methods and their controls. Rule: first 4 high-contrast size-2 cases (file order) of distinct
predicates; no selection on outcomes."""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.marker_study import cases, render
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results/raw"; FIG = ROOT / "paper/figures"
INK, BLUE, ORANGE, GREY = "#33332f", "#2a78d6", "#eb6834", "#8b8a84"
plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42, "text.color": INK})
METHODS = [("Qwen2.5-VL-7B (control)", "marker_study/qwen25vl_7b", None), ("DeepEyes-7B", "deepeyes_baseline", "outcome"), ("HiDe", "hide_baseline", "outcome"), ("Thyme", "thyme_baseline", "outcome"),
           ("ZoomEye", "zoomeye_baseline", "outcome"), ("ActiveScope", "activescope_baseline", "outcome_activescope"), ("DyFo", "dyfo_baseline", "outcome"), ("EGG (LLaVA-1.6)", "egg_baseline", "outcome"), ("Q-Zoom", "qzoom_baseline", "outcome_qzoom")]
def load(f):
    d = pd.read_json(RAW / f"{f}.jsonl", lines=True).drop_duplicates("row_id")
    if f.startswith("marker_study"): d = d[d.condition == "NONE"].set_index("case")
    else: d = d.set_index("row_id")
    return d
def main():
    D = {m: load(f) for m, f, _ in METHODS}; picked = []; seen = set()
    for c in cases():
        if c["cname"] == "yellow_high_contrast" and c["size"] == 2 and c["pred"] not in seen and c["margin"] == 60: picked.append(c); seen.add(c["pred"])
        if len(picked) == 4: break
    fig, axs = plt.subplots(len(picked), 2, figsize=(7.2, 1.75 * len(picked)), gridspec_kw={"width_ratios": [1, 3.3]})
    for i, c in enumerate(picked):
        dec = c["scene"].objects[-1]; axs[i, 0].imshow(render(c["scene"], c["rgb"])); axs[i, 0].set_xticks([]); axs[i, 0].set_yticks([]); axs[i, 0].plot(dec.cx, dec.cy, "o", mfc="none", mec="#e34948", ms=11, mew=0.9)
        axs[i, 0].set_ylabel(f"{c['pred']}: truth yellow", fontsize=6.5); ax = axs[i, 1]; ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.axis("off")
        for k, (m, f, col) in enumerate(METHODS):
            d = D[m]; row = d.loc[c["rid"]]; oc = row["outcome"] if col is None else row[col]; ac = [k for k in row.index if k.startswith("answer") and ("direct" not in k) and ("vanilla" not in k)]; ans = str(row[ac[0]]).strip().split("\n")[-1][:14] if ac else ""
            x, y = (k % 3), 2 - (k // 3); color = BLUE if oc == "CORRECT" else ORANGE if oc == "STALE" else GREY
            ax.text(x + 0.03, y + 0.55, m, fontsize=6.2, va="center"); ax.text(x + 0.03, y + 0.2, f"{'correct' if oc == 'CORRECT' else 'stale' if oc == 'STALE' else 'other'}: {ans}", fontsize=6.2, va="center", color=color, fontweight="bold")
    fig.tight_layout(pad=0.3); fig.savefig(FIG / "fig_qualitative_methods.pdf"); plt.close(fig)
if __name__ == "__main__": main()
