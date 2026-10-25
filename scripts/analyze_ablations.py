"""Aggregate results/raw/ablations/*.jsonl -> results/aggregated/ablations.json, tables, figures (Sec. 9)."""
from __future__ import annotations
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm, pct_tex, fmt_p
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "ablations"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
BLUE, ORANGE, AQUA, VIOLET, INK, GRID, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#33332f", "#d9d8d2", "#8b8a84"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
NAME = {"qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B"}

def load(abl, model):
    p = RAW / f"{abl}_{model}.jsonl"
    if not p.exists(): return None
    d = pd.read_json(p, lines=True).drop_duplicates("row_id"); d["c"] = d.outcome == "CORRECT"; return d

def rate(s): k, n = int(s.sum()), len(s); lo, hi = wilson(k, n); return k / n, lo, hi, n

def dot_rows(ax, labels, vals, color, ref=None):
    y = np.arange(len(labels))[::-1]
    for yi, (r, lo, hi, n) in zip(y, vals): ax.plot([100 * lo, 100 * hi], [yi, yi], color=color, lw=1.2); ax.plot(100 * r, yi, "o", color=color, ms=3.5)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    if ref is not None: ax.axvline(100 * ref, color=GREY, lw=0.7, ls=":")
    ax.set_xlim(0, 100); ax.grid(axis="x", color=GRID, lw=0.4)

def main():
    R = {}
    for model in NAME:
        r = R[model] = {}
        # A03
        d = load("A03", model)
        if d is not None:
            r["A03"] = {col: {v: dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) for v, g in dd.groupby("variant")} for col, dd in d.groupby("color")}
        d = load("A04", model)
        if d is not None:
            h = d[d.color == "yellow_high_contrast"].copy(); h["bin"] = pd.cut(h.grid_phase_px, [-1, 7, 14, 21, 28]); r["A04"] = {str(b): dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) for b, g in h.groupby("bin", observed=True)}
            r["A04_by_shift"] = {int(s): dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) for s, g in h.groupby("shift")}
        d = load("A05_A23", model)
        if d is not None:
            g = d[d.variant == "contrast_size_aa"]; r["A05"] = {f"a{a}_s{s}_aa{aa}": rate(x.c)[0] for (a, s, aa), x in g.groupby(["alpha", "size", "aa"])}
            t = d[d.variant == "texture"]; r["A05_texture"] = {int(s): dict(zip(("rate", "lo", "hi", "n"), rate(x.c))) for s, x in t.groupby("size")}
        d = load("A06_A15", model)
        if d is not None: r["A06_A15"] = {v: {"outcomes": g.outcome.value_counts().to_dict(), "n": len(g)} for v, g in d.groupby("variant")}
        d = load("A07", model)
        if d is not None:
            h = d[d.color == "yellow_high_contrast"]; r["A07"] = {float(s): dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) | {"ntok": float(g.ntok.mean()), "latency": float(g.latency.mean())} for s, g in h.groupby("scale")}
        d = load("A08", model)
        if d is not None:
            d["kind"] = d.variant.str.replace(r"\d+_s\d+", "", regex=True).str.replace(r"random\d+_s\d", "random", regex=True)
            r["A08"] = {v: dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) | {"views": float(g.n_views.mean()), "ntok": float(g.ntok.mean()), "latency": float(g.latency.mean())} for v, g in d.groupby(d.variant.str.replace(r"_s\d$", "", regex=True))}
        d = load("A13_A24", model)
        if d is not None:
            rc = {}
            for cond, g in d[d.color == "yellow_high_contrast"].groupby("variant"):
                g = g.sort_values("conf", ascending=False); err = (~g.c).astype(float).values; cum = np.cumsum(err) / np.arange(1, len(err) + 1); cov = np.arange(1, len(err) + 1) / len(err)
                from sklearn.metrics import roc_auc_score
                rc[cond] = {"aurc": float(np.mean(cum)), "full_risk": float(err.mean()), "auroc_conf_vs_correct": float(roc_auc_score(g.c.astype(int), g.conf)) if g.c.nunique() > 1 else None,
                            "unsafe_stale_rate": float((g.outcome == "STALE").mean()), "cov": cov.tolist(), "risk": cum.tolist()}
            r["A13_A24"] = rc
        d = load("A17", model)
        if d is not None:
            h = d[d.color == "yellow_high_contrast"]; r["A17"] = {f"{c}/{p}": dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) for (c, p), g in h.groupby(["cond", "prompt"])}
        d = load("A22", model)
        if d is not None: r["A22"] = {f"{v}|{c}": dict(zip(("rate", "lo", "hi", "n"), rate(g.c))) for (v, c), g in d.groupby(["variant", "color"])}
    (AGG / "ablations.json").write_text(json.dumps(R, indent=1, default=float))
    order = ["clean", "unchanged", "n1", "n2_same", "n4_same", "n2_conflict", "n4_conflict", "tie_same_answer", "tie_conflict"]
    truth = {"clean": "pre-edit colour", "unchanged": "pre-edit colour", "n1": "yellow", "n2_same": "yellow", "n4_same": "yellow", "n2_conflict": "yellow", "n4_conflict": "yellow", "tie_same_answer": "yellow", "tie_conflict": "ambiguous"}
    tex = [r"\begin{tabular}{llcc}", r"\toprule", r"Variant (A06/A15) & Correct answer & Qwen2.5-VL-3B & Qwen3-VL-4B \\", r"\midrule"]
    def cell(m, v):
        o = R.get(m, {}).get("A06_A15", {}).get(v)
        if not o: return "--"
        n = o["n"]; k = {c: o["outcomes"].get(c, 0) for c in o["outcomes"]}
        main = "CORRECT" if truth[v] != "ambiguous" else None
        return (f"{100*k.get('CORRECT',0)/n:.0f}\\% correct, {100*k.get('STALE',0)/n:.0f}\\% stale" if main else f"{100*k.get('YELLOW_ONLY',0)/n:.0f}/{100*k.get('ORANGE_ONLY',0)/n:.0f}/{100*k.get('BOTH_MENTIONED',0)/n:.0f}\\% Y/O/both")
    for v in order: tex.append(f"{v.replace('_', ' ')} & {truth[v]} & {cell('qwen25vl_3b', v)} & {cell('qwen3vl_4b', v)} \\\\")
    tex += [r"\midrule", r"Question type (A22) & Correct answer & & \\", r"\midrule"]
    for v, lab, tr in [("count", "count objects", "4"), ("count_clean", "count (no decoy)", "3"), ("exist_yellow", "'is there a yellow object?'", "yes"), ("exist_yellow_clean", "same, no decoy", "no"), ("negation", "which object is not R/G/B?", "yellow")]:
        c2 = lambda m: (f"{100*R[m]['A22'][v + '|yellow_high_contrast']['rate']:.0f}\\%" if m in R and "A22" in R[m] and (v + "|yellow_high_contrast") in R[m]["A22"] else "--")
        tex.append(f"{lab} & {tr} & {c2('qwen25vl_3b')} & {c2('qwen3vl_4b')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_a06_a22.tex").write_text("\n".join(tex) + "\n")
    # ---------------- Figure: ablation matrix (qwen25vl_3b primary) ----------------
    m = "qwen25vl_3b"; r = R[m]; fig = plt.figure(figsize=(7.2, 6.3)); gs = fig.add_gridspec(3, 3, hspace=0.62, wspace=0.55)
    if "A03" in r:
        ax = fig.add_subplot(gs[0, 0]); hc = r["A03"]["yellow_high_contrast"]; names = sorted(hc, key=lambda k: -hc[k]["rate"]); dot_rows(ax, [n.replace("_", " ") for n in names], [(hc[n]["rate"], hc[n]["lo"], hc[n]["hi"], hc[n]["n"]) for n in names], BLUE, hc.get("native", {}).get("rate")); ax.set_title("A03 pre-processing (high-contrast)", fontsize=7.5); ax.set_xlabel("Correct (%)"); ax.tick_params(axis="y", labelsize=5.5)
    if "A04_by_shift" in r:
        ax = fig.add_subplot(gs[0, 1]); sh = r["A04_by_shift"]; xs = sorted(sh); ax.errorbar(xs, [100 * sh[x]["rate"] for x in xs], yerr=[[100 * (sh[x]["rate"] - sh[x]["lo"]) for x in xs], [100 * (sh[x]["hi"] - sh[x]["rate"]) for x in xs]], color=BLUE, marker="o", ms=3, lw=1, capsize=1.5)
        ax.set_title("A04 decoy shift along cross-axis", fontsize=7.5); ax.set_xlabel("Shift (px); token grid = 28 px"); ax.set_ylabel("Correct (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, lw=0.4)
    if "A05" in r:
        for k, aa in enumerate((1, 4)):
            ax = fig.add_subplot(gs[0, 2]) if k == 0 else None
        ax = fig.add_subplot(gs[0, 2]); alphas = sorted({float(s.split("_")[0][1:]) for s in r["A05"]}); sizes = sorted({int(s.split("_")[1][1:]) for s in r["A05"]})
        M = np.array([[100 * r["A05"].get(f"a{a}_s{s}_aa1", np.nan) for a in alphas] for s in sizes]); im = ax.imshow(M, origin="lower", cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(alphas))); ax.set_xticklabels(alphas); ax.set_yticks(range(len(sizes))); ax.set_yticklabels([2 * s for s in sizes]); ax.set_xlabel("Contrast $\\alpha$"); ax.set_ylabel("Decoy diameter (px)"); ax.set_title("A05/A23 contrast $\\times$ size (no AA)", fontsize=7.5)
        for i in range(len(sizes)):
            for j in range(len(alphas)):
                if np.isfinite(M[i, j]): ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=5.5, color=INK if M[i, j] < 60 else "white")
    if "A06_A15" in r:
        ax = fig.add_subplot(gs[1, :2]); vs = list(r["A06_A15"]); order = ["clean", "unchanged", "n1", "n2_same", "n4_same", "n2_conflict", "n4_conflict", "tie_same_answer", "tie_conflict"]; vs = [v for v in order if v in vs]
        cats = ["CORRECT", "STALE", "OTHER", "YELLOW_ONLY", "ORANGE_ONLY", "BOTH_MENTIONED"]; cols = {"CORRECT": BLUE, "STALE": ORANGE, "OTHER": GREY, "YELLOW_ONLY": AQUA, "ORANGE_ONLY": VIOLET, "BOTH_MENTIONED": "#eda100"}
        bottom = np.zeros(len(vs))
        for c in cats:
            vals = np.array([100 * r["A06_A15"][v]["outcomes"].get(c, 0) / r["A06_A15"][v]["n"] for v in vs])
            if vals.sum() == 0: continue
            ax.bar(range(len(vs)), vals, bottom=bottom, color=cols[c], width=0.7, label=c.replace("_", " ").title(), edgecolor="white", lw=0.5); bottom += vals
        ax.set_xticks(range(len(vs))); ax.set_xticklabels([v.replace("_", "\n") for v in vs], fontsize=6); ax.set_ylabel("Share of answers (%)"); ax.set_title("A06/A15 decoy count, consistency and transition type (truth: see text)", fontsize=7.5); ax.legend(frameon=False, fontsize=5.5, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.28))
    if "A07" in r:
        ax = fig.add_subplot(gs[1, 2]); xs = sorted(r["A07"]); ax.errorbar(range(len(xs)), [100 * r["A07"][x]["rate"] for x in xs], yerr=[[100 * (r["A07"][x]["rate"] - r["A07"][x]["lo"]) for x in xs], [100 * (r["A07"][x]["hi"] - r["A07"][x]["rate"]) for x in xs]], color=BLUE, marker="o", ms=3, lw=1, capsize=1.5)
        ax.set_xticks(range(len(xs))); ax.set_xticklabels([f"{x:g}$\\times$" for x in xs], fontsize=6); ax.set_title("A07 input resolution", fontsize=7.5); ax.set_xlabel("Scale of 512 px input"); ax.set_ylabel("Correct (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, lw=0.4)
    if "A08" in r:
        ax = fig.add_subplot(gs[2, 0]); a8 = r["A08"]
        rnd = [(a8[f"random{b}"]["views"], 100 * a8[f"random{b}"]["rate"]) for b in (1, 2, 4, 8) if f"random{b}" in a8]
        if rnd: ax.plot(*zip(*rnd), "-o", color=GREY, ms=3, lw=1, label="random tiles")
        uni = [(a8[f"uniform_g{g}"]["views"], 100 * a8[f"uniform_g{g}"]["rate"]) for g in (2, 3, 4) if f"uniform_g{g}" in a8]
        if uni: ax.plot(*zip(*uni), "-s", color=BLUE, ms=3, lw=1, label="uniform grid")
        if "oracle_tile_g4" in a8: ax.plot([1], [100 * a8["oracle_tile_g4"]["rate"]], "*", color=ORANGE, ms=7, label="oracle tile")
        if "global_only" in a8: ax.axhline(100 * a8["global_only"]["rate"], color=INK, lw=0.7, ls=":", label="global only")
        ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("Extra views"); ax.set_ylabel("Correct (%)"); ax.set_title("A08/A21 view budget", fontsize=7.5); ax.legend(frameon=False, fontsize=5.5); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, lw=0.4)
    if "A13_A24" in r:
        ax = fig.add_subplot(gs[2, 1])
        for cond, col in (("NONE", INK), ("BOX", ORANGE), ("ARROW", BLUE)):
            if cond in r["A13_A24"]: ax.plot(r["A13_A24"][cond]["cov"], [100 * x for x in r["A13_A24"][cond]["risk"]], color=col, lw=1.1, label=f"{cond.title()} (AURC {100*r['A13_A24'][cond]['aurc']:.0f})")
        ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk (%)"); ax.set_title("A13/A24 risk--coverage", fontsize=7.5); ax.legend(frameon=False, fontsize=5.5); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, lw=0.4)
    if "A17" in r:
        ax = fig.add_subplot(gs[2, 2]); prompts = ["constrained", "freeform", "cot"]; conds = [("NONE", INK), ("BOX", ORANGE), ("ARROW", BLUE)]
        for j, (c, col) in enumerate(conds):
            ys = [100 * r["A17"].get(f"{c}/{p}", {"rate": np.nan})["rate"] for p in prompts]; ax.bar(np.arange(3) + 0.26 * (j - 1), ys, 0.24, color=col, label=c.title())
        ax.set_xticks(range(3)); ax.set_xticklabels(prompts, fontsize=6); ax.set_ylabel("Correct (%)"); ax.set_title("A17 prompt style", fontsize=7.5); ax.legend(frameon=False, fontsize=5.5); ax.set_ylim(0, 100); ax.grid(axis="y", color=GRID, lw=0.4)
    fig.savefig(FIG / "fig_ablation_matrix.pdf", bbox_inches="tight"); plt.close(fig); print({k: list(v) for k, v in R.items()})

if __name__ == "__main__": main()
