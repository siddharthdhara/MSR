"""Aggregate results/raw/marker_study/*.jsonl -> tables (results/tables) + figures (paper/figures) for Sec. 7."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm, pct_tex, fmt_p

ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "marker_study"
AGG = ROOT / "results" / "aggregated"; TAB = ROOT / "results" / "tables"; FIG = ROOT / "paper" / "figures"
sys.path.insert(0, str(ROOT)); from ads.models.vlm_zoo import ZOO
ORDER = ["llavaov_0.5b", "smolvlm2_2b", "internvl3_2b", "qwen25vl_3b", "qwen3vl_4b", "qwen25vl_7b", "llavaov_7b", "internvl3_8b", "qwen3vl_8b"]
NAME = {"llavaov_0.5b": "LLaVA-OV-0.5B", "smolvlm2_2b": "SmolVLM2-2.2B", "internvl3_2b": "InternVL3-2B", "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B",
        "qwen25vl_7b": "Qwen2.5-VL-7B", "llavaov_7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl_8b": "Qwen3-VL-8B"}
from scripts.figstyle import BLUE, ORANGE, AQUA, VIOLET, INK, GRID, RED, apply as _apply_style, style_axis
_apply_style()
COND_SHOW = [("NONE", "No marker"), ("SENT_ONLY", "Sentence only"), ("TEXT_HINT", "Text coords"), ("ARROW_NEARBY", "Arrow (decoy)"), ("ARROW_ALL", "Arrows (all)"),
             ("THIN_BOX", "Thin box on edge"), ("BOX_UNLABELED", "Box, 6px gap"), ("BOX_LABELED", "Box + label"), ("OTHERS_BOX", "Boxes on others"), ("ALL_BOX", "SAM3 set-of-marks")]
PADS = [0, 2, 4, 8, 16, 32]

def load():
    out = {}
    for m in ORDER:
        p = RAW / f"{m}.jsonl"
        if p.exists(): out[m] = pd.read_json(p, lines=True).drop_duplicates("row_id")
    return out

def piv(d, color="yellow_high_contrast"):
    h = d[d.color == color]; return h.assign(c=(h.outcome == "CORRECT")).pivot_table(index="case", columns="condition", values="c", aggfunc="first")

KEY = [("NONE", "None"), ("SENT_ONLY", "Sentence"), ("ARROW_NEARBY", "Arrow"), ("THIN_BOX", "Box on edge"), ("BOX_UNLABELED", "Box 6px"), ("PAD32", "Box 32px"), ("ALL_BOX", "SAM3 marks"), ("TEXT_HINT", "Text hint")]

def by_size():
    """size-stratified rates/tests (4-px vs 16-px decoys) -> table + JSON; geometry dose-response figure."""
    D = load(); out = {}; geo = json.loads((AGG / "marker_geometry.json").read_text())
    for m, d in D.items():
        out[m] = {}
        for sz in (2, 8):
            h = d[(d.color == "yellow_high_contrast") & (d.decoy_size_px == sz)]; P = h.assign(c=(h.outcome == "CORRECT")).pivot_table(index="case", columns="condition", values="c", aggfunc="first")
            out[m][sz] = {"n_cases": len(P), "rates": {}, "tests": {}}
            for c, _ in KEY:
                if c in P.columns:
                    col = P[c].dropna().astype(bool); k, n = int(col.sum()), len(col); lo, hi = wilson(k, n); out[m][sz]["rates"][c] = {"k": k, "n": n, "rate": k / n, "ci": [lo, hi]}
            ps = {}
            for c, _ in KEY[2:]:
                if c in P.columns and "NONE" in P.columns:
                    ok = P[[c, "NONE"]].dropna().astype(bool); oa, ob, p = mcnemar(ok[c], ok["NONE"]); out[m][sz]["tests"][f"{c} vs NONE"] = {"only_cond": oa, "only_none": ob, "p": p}; ps[f"{c} vs NONE"] = p
            for k, v in holm(ps).items(): out[m][sz]["tests"][k]["p_holm"] = v
    CK = [("NONE", "None"), ("SENT_ONLY", "Sent."), ("ARROW_NEARBY", "Arrow"), ("THIN_BOX", "Edge box"), ("BOX_UNLABELED", "Box 6"), ("PAD32", "Box 32"), ("TEXT_HINT", "Text")]
    tex = [r"\begin{tabular}{l" + "c" * len(CK) + "}", r"\toprule", "Model & " + " & ".join(l for _, l in CK) + r" \\", r"\midrule"]
    for m in out:
        cells = []
        for c, _ in CK:
            r = out[m][2]["rates"].get(c)
            if r is None: cells.append("--"); continue
            t = out[m][2]["tests"].get(f"{c} vs NONE"); cells.append(f"{r['rate']*100:.0f}" + (r"$^{*}$" if t and t.get("p_holm", 1.0) < 0.05 else ""))
        tex.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_marker_size_small_compact.tex").write_text("\n".join(tex) + "\n")
    (AGG / "marker_study_by_size.json").write_text(json.dumps(out, indent=1, default=float))
    for sz, name in ((2, "small"), (8, "large")):
        tex = [r"\begin{tabular}{l" + "c" * len(KEY) + "}", r"\toprule", "Model & " + " & ".join(f"\\rotatebox{{60}}{{{l}}}" for _, l in KEY) + r" \\", r"\midrule"]
        for m in out:
            cells = []
            for c, _ in KEY:
                r = out[m][sz]["rates"].get(c)
                if r is None: cells.append("--"); continue
                t = out[m][sz]["tests"].get(f"{c} vs NONE"); sig = r"$^{*}$" if t and t.get("p_holm", 1.0) < 0.05 else ""
                cells.append(f"{r['rate']*100:.0f}{sig}")
            tex.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / f"table_marker_size_{name}.tex").write_text("\n".join(tex) + "\n")
    # geometry dose-response: correct rate vs distance from nearest marker pixel to decoy (decoy-targeting conditions only)
    TARGET = ["BOX_LABELED", "BOX_UNLABELED", "THIN_BOX", "ARROW_NEARBY"] + [f"PAD{g}" for g in PADS]; bins = [-1, 0, 3, 6, 10, 20, 40, 400]; labs = ["0", "1-3", "4-6", "7-10", "11-20", "21-40", ">40"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.3), sharey=True); res = {}
    for ax, sz in zip(axs, (2, 8)):
        style_axis(ax)
        for i, (m, d) in enumerate(D.items()):
            h = d[(d.color == "yellow_high_contrast") & (d.decoy_size_px == sz) & d.condition.isin(TARGET)].copy(); h["dmin"] = h.row_id.map(lambda r: (geo.get(r) or {}).get("dmin")); h = h[h.dmin.notna()]
            h["b"] = pd.cut(h.dmin, bins, labels=labs); g = h.groupby("b", observed=True).apply(lambda x: (x.outcome == "CORRECT").mean()); res[f"{m}|{sz}"] = g.to_dict()
            ax.plot([labs.index(b) for b in g.index], 100 * g.values, "-o", ms=2.6, lw=0.7, alpha=0.4, color=["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#e87ba4", "#008300", "#e34948", "#6c757d"][i % 9], label=NAME[m], zorder=2)
        M = np.array([[res[f"{m}|{sz}"].get(b, np.nan) for b in labs] for m in D], float)
        ax.plot(range(len(labs)), 100 * np.nanmean(M, 0), "-s", color=RED, lw=2.4, ms=5, label="Mean over models", zorder=5, mec="white", mew=0.6)
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs)
        ax.set_xlabel("Distance from nearest marker pixel to decoy (px)"); ax.set_title(f"{2*sz}-px decoys", fontsize=9, fontweight="bold"); ax.set_ylim(0, 100)
    axs[0].set_ylabel("Correct, high-contrast (%)")
    leg = axs[1].legend(frameon=False, fontsize=5.8, ncol=2, loc="lower right")
    for txt in leg.get_texts():
        if txt.get_text() == "Mean over models": txt.set_color(RED); txt.set_fontweight("bold")
    fig.suptitle("Accuracy recovers only once the marker sits far from the decoy", fontsize=9.2, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0.012, 0, 1, 0.90)); fig.savefig(FIG / "fig_marker_distance.pdf"); plt.close(fig)
    (AGG / "marker_distance_curves.json").write_text(json.dumps(res, default=float, indent=1))

def main():
    by_size()
    D = load(); res = {}; pv = {}
    for m, d in D.items():
        P = piv(d); res[m] = {}
        for cond in P.columns:
            col = P[cond].dropna().astype(bool); k, n = int(col.sum()), len(col); lo, hi = wilson(k, n)
            res[m][cond] = {"k": k, "n": n, "rate": k / n, "ci": [lo, hi]}
        pv[m] = P
    tests = {}
    for m, P in pv.items():
        tests[m] = {}
        for cond in P.columns:
            for ref in ("NONE", "SENT_ONLY", "ARROW_NEARBY"):
                if ref not in P.columns or cond == ref: continue
                ok = P[[cond, ref]].dropna().astype(bool)
                if len(ok) == 0: continue
                oa, ob, p = mcnemar(ok[cond], ok[ref]); tests[m][f"{cond} vs {ref}"] = {"only_cond": oa, "only_ref": ob, "p": p, "n": len(ok)}
        hp = holm({k: v["p"] for k, v in tests[m].items()})
        for k, v in hp.items(): tests[m][k]["p_holm"] = v
    (AGG / "marker_study.json").write_text(json.dumps({"rates_high_contrast": res, "paired_tests": tests, "low_contrast_none": {m: float(piv(d, "near_background_low_contrast").get("NONE", pd.Series(dtype=float)).mean()) for m, d in D.items()}}, indent=1, default=float))
    # ---- Table: model x condition (high-contrast), * = Holm-significant vs NONE
    cols = [c for c, _ in COND_SHOW]
    tex = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule", "Model & " + " & ".join(f"\\rotatebox{{60}}{{{l}}}" for _, l in COND_SHOW) + r" \\", r"\midrule"]
    for m in res:
        cells = []
        for c in cols:
            r = res[m].get(c)
            if r is None: cells.append("--"); continue
            sig = ""
            t = tests[m].get(f"{c} vs NONE")
            if t and t["p_holm"] < 0.05: sig = r"$^{*}$"
            cells.append(f"{r['rate']*100:.1f}{sig}")
        tex.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_marker_study.tex").write_text("\n".join(tex) + "\n")
    # ---- Table: key paired contrasts
    keys = [("BOX_UNLABELED vs NONE", "box vs none"), ("BOX_UNLABELED vs SENT_ONLY", "box vs sentence"), ("ARROW_NEARBY vs NONE", "arrow vs none"), ("ARROW_NEARBY vs BOX_UNLABELED", None)]
    tex = [r"\begin{tabular}{lcccc}", r"\toprule", r"Model & Box vs.\ none & Box vs.\ sentence-only & Arrow vs.\ none & PAD32 vs.\ none \\", r"\midrule"]
    for m in res:
        def cell(k):
            t = tests[m].get(k)
            return "--" if not t else f"{t['only_cond']}/{t['only_ref']} ({fmt_p(t['p_holm'])})"
        tex.append(f"{NAME[m]} & {cell('BOX_UNLABELED vs NONE')} & {cell('BOX_UNLABELED vs SENT_ONLY')} & {cell('ARROW_NEARBY vs NONE')} & {cell('PAD32 vs NONE')} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_marker_contrasts.tex").write_text("\n".join(tex) + "\n")
    # ---- Figure: delta heatmap (diverging, grey midpoint)
    models = list(res); M = np.full((len(models), len(cols) - 1), np.nan); cc = [c for c in cols if c != "NONE"]
    for i, m in enumerate(models):
        for j, c in enumerate(cc):
            if c in res[m] and "NONE" in res[m]: M[i, j] = 100 * (res[m][c]["rate"] - res[m]["NONE"]["rate"])
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(models) + 1.3)); lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 50
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("div", [ORANGE, "#f1f0ec", BLUE]); im = ax.imshow(M, cmap=cm, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(cc))); ax.set_xticklabels([dict(COND_SHOW)[c] for c in cc], rotation=40, ha="right"); ax.set_yticks(range(len(models))); ax.set_yticklabels([NAME[m] for m in models])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                t = tests[models[i]].get(f"{cc[j]} vs NONE"); star = "*" if t and t.get("p_holm", 1.0) < 0.05 else ""
                ax.text(j, i, f"{M[i,j]:+.0f}{star}", ha="center", va="center", fontsize=6.5, color=INK)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Change in correct rate vs.\\ no marker (pp)"); cb.outline.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "fig_marker_delta_heatmap.pdf"); plt.close(fig)
    # ---- Figure: dose-response vs gap
    fig, ax = plt.subplots(figsize=(3.4, 2.7)); cols_m = [BLUE, ORANGE, AQUA, VIOLET, "#eda100", "#e87ba4", "#008300", "#e34948", "#6c757d"]
    for i, m in enumerate(models):
        ys, lo, hi, xs = [], [], [], []
        for g in PADS:
            r = res[m].get(f"PAD{g}")
            if r: xs.append(g); ys.append(100 * r["rate"]); lo.append(100 * r["ci"][0]); hi.append(100 * r["ci"][1])
        if not xs: continue
        ax.plot(range(len(xs)), ys, "-o", color=cols_m[i % 9], lw=1.2, ms=3, label=NAME[m]); 
        if m == "qwen25vl_3b": ax.fill_between(range(len(xs)), lo, hi, color=cols_m[i % 9], alpha=0.15, lw=0)
        if "NONE" in res[m]: ax.axhline(100 * res[m]["NONE"]["rate"], color=cols_m[i % 9], lw=0.6, ls=":")
    ax.set_xticks(range(len(PADS))); ax.set_xticklabels(PADS); ax.set_xlabel("Gap between box outline and decoy (px)"); ax.set_ylabel("Correct rate, high-contrast (%)")
    ax.grid(axis="y", color=GRID, lw=0.5); ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower right"); fig.tight_layout(); fig.savefig(FIG / "fig_marker_dose_response.pdf"); plt.close(fig)
    print("models:", models)

if __name__ == "__main__": main()
