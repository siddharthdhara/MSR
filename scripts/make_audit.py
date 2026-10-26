"""Published-method audit: per-method counts vs matched control, McNemar, dumbbell figure, supplement longtable, audit_methods.json.
Method rows come from results/raw/<name>_baseline.jsonl (208 ADS-Core cases). Control kinds: same-file column, or the unmarked answer of the same
backbone from results/raw/marker_study/<model>.jsonl (condition NONE)."""
from __future__ import annotations
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
from scripts.figstyle import BLUE, ORANGE, INK, GRID, GREY, RED, apply as _apply_style, style_axis
_apply_style()
# name, cite, year, backbone, license, file, method col, control (kind, arg, label)
SPEC = [
 ("V*/SEAL (search never triggered)", "vstar", "2024", "LLaVA-1.5-7B-based", "MIT", "vstar_baseline", "outcome", None),
 ("V*/SEAL (search forced)", "vstar", "2024", "LLaVA-1.5-7B-based", "MIT", "vstar_forced_search_baseline", "outcome", ("file", "vstar_baseline", "outcome", "V* default")),
 ("ZoomEye", "zoomeye", "2025", "Qwen2.5-VL-3B", "none", "zoomeye_baseline", "outcome", ("zoo", "qwen25vl_3b", "Qwen2.5-VL-3B direct")),
 ("ActiveScope", "activescope", "2026", "Qwen3-VL-4B", "none", "activescope_baseline", "outcome_activescope", ("col", "outcome_direct", "Qwen3-VL-4B direct")),
 ("DeepEyes-7B", "deepeyes", "2026", "Qwen2.5-VL-7B (RL)", "Apache-2.0", "deepeyes_baseline", "outcome", ("zoo", "qwen25vl_7b", "Qwen2.5-VL-7B direct")),
 ("AdaptVision-7B", "adaptvision", "2026", "Qwen2.5-VL-7B (RL)", "see repo", "adaptvision_baseline", "outcome", ("zoo", "qwen25vl_7b", "Qwen2.5-VL-7B direct")),
 ("Q-Zoom", "qzoom", "2026", "Qwen2.5-VL-3B", "Apache-2.0", "qzoom_baseline", "outcome_qzoom", ("col", "outcome_vanilla", "same weights, ROI off")),
 ("Visual Funnel", "visualfunnel", "2026", "Qwen2.5-VL-3B", "none", "visual_funnel_baseline", "outcome_vf", ("col", "outcome_original", "its original answer")),
 ("Entropy-Gradient Grounding", "egg", "2026", "LLaVA-1.6-7B", "none", "egg_baseline", "outcome", ("col", "direct_outcome", "same weights, no refinement")),
 ("HiDe", "hide", "2025", "Qwen2.5-VL-7B", "MIT", "hide_baseline", "outcome", ("col", "direct_outcome", "same weights, no HiDe")),
 ("Zoom-Refine", "zoomrefine", "2025", "InternVL3-8B", "Apache-2.0", "zoomrefine_baseline", "outcome", ("col", "direct_outcome", "stage-1 answer")),
 ("ViCrop", "vicrop", "2025", "Qwen2.5-VL-3B", "none", "vicrop_baseline", "outcome", ("col", "direct_outcome", "same weights, no crop")),
 ("GRIT", "grit", "2025", "GRIT-Qwen2.5-VL-3B", "MIT", "grit_baseline", "outcome", ("col", "direct_outcome", "same weights, no grounding")),
 ("DyFo", "dyfo", "2025", "Qwen2-VL-7B", "Apache-2.0", "dyfo_baseline", "outcome", ("col", "direct_outcome", "Qwen2-VL-7B direct")),
 ("Chain-of-Focus", "cof", "2025", "Qwen2.5-VL-7B (RL)", "none", "cof_baseline", "outcome", ("zoo", "qwen25vl_7b", "Qwen2.5-VL-7B direct")),
 ("Pixel Reasoner", "pixelreasoner", "2025", "Qwen2.5-VL-7B (RL)", "MIT", "pixelreasoner_baseline", "outcome", ("col", "direct_outcome", "same weights, no tools")),
 ("VisionThink", "visionthink", "2025", "Qwen2.5-VL-7B (RL)", "Apache-2.0", "visionthink_baseline", "outcome", ("col", "direct_outcome", "downsampled only")),
 ("Thyme", "thyme", "2025", "Qwen2.5-VL-7B (RL)", "Apache-2.0", "thyme_baseline", "outcome", ("col", "direct_outcome", "same weights, plain chat")),
 ("Mini-o3", "minio3", "2025", "Qwen2.5-VL-7B (RL)", "Apache-2.0", "minio3_baseline", "outcome", ("col", "direct_outcome", "same weights, no tools")),
 ("Visual CoT", "viscot", "2024", "LLaVA-1.5 (VisCoT)", "Apache-2.0", "viscot_baseline", "outcome", ("col", "direct_outcome", "same weights, no box step")),
 ("DeepEyesV2", "deepeyesv2", "2025", "Qwen2.5-VL-7B (RL)", "Apache-2.0", "deepeyesv2_baseline", "outcome", ("col", "direct_outcome", "same weights, no tools")),
 ("Chain-of-Spot", "chainofspot", "2024", "LLaVA-1.5-13B", "Apache-2.0", "chainofspot_baseline", "outcome", ("col", "direct_outcome", "same weights")),
 ("RAP", "rap", "2025", "LLaVA-1.5-7B + VisRAG retriever", "none", "rap_baseline", "outcome", ("col", "direct_outcome", "same weights")),
 ("Graph-of-Mark", "gom", "2026", "LLaVA-1.5-7B + YOLOv8x/SAM-HQ", "MIT", "graphofmark_baseline", "outcome", ("col", "direct_outcome", "same weights, no marks")),
]

def load(name):
    p = RAW / f"{name}.jsonl"
    if not p.exists(): return None
    d = pd.read_json(p, lines=True).drop_duplicates("row_id"); d = d[d.status == "OK"] if "status" in d else d
    return d.set_index("row_id")

def main():
    rows = []; zoo = {}
    for name, cite, year, bb, lic, f, col, ctl in SPEC:
        d = load(f)
        if d is None or len(d) < 100: continue
        n = len(d); m = (d[col] == "CORRECT"); hc = d.color == "yellow_high_contrast"
        r = {"method": name, "cite": cite, "year": year, "backbone": bb, "license": lic, "n_rows": n, "complete": n >= 208, "k_hc": int(m[hc].sum()), "n_hc": int(hc.sum()), "k_lc": int(m[~hc].sum()), "n_lc": int((~hc).sum())}
        if ctl:
            kind = ctl[0]
            if kind == "col": c = (d[ctl[1]] == "CORRECT")
            elif kind == "zoo":
                z = zoo.get(ctl[1]);
                if z is None:
                    z = pd.read_json(RAW / "marker_study" / f"{ctl[1]}.jsonl", lines=True).drop_duplicates("row_id"); z = z[z.condition == "NONE"].set_index("case"); zoo[ctl[1]] = z
                c = (z.reindex(d.index).outcome == "CORRECT")
            else: c = (load(ctl[1]).reindex(d.index)[ctl[2]] == "CORRECT")
            ok = c.notna() if hasattr(c, "notna") else None; mm, cc = m[ok].astype(bool), c[ok].astype(bool)
            oa, ob, p = mcnemar(mm, cc); r.update({"control": ctl[-1], "k_hc_ctl": int(cc[hc[ok]].sum()), "only_method": oa, "only_control": ob, "p": p})
        rows.append(r)
    methods = [r for r in rows if r["method"] != "V*/SEAL (search forced)"]
    wc = [r for r in methods if "control" in r]
    corrected = holm({r["method"]: r["p"] for r in wc})
    for r in wc:
        r["p_holm"] = corrected[r["method"]]
    (AGG / "audit_methods.json").write_text(json.dumps({"n_methods": len(methods), "rows": rows}, indent=1, default=float))
    # ---- dumbbell
    wc.sort(key=lambda r: (r["k_hc"] - r["k_hc_ctl"]))
    fig, ax = plt.subplots(figsize=(4.5, 0.145 * len(wc) + 0.7)); y = np.arange(len(wc))
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    n_worse = n_better = n_ns = 0
    for yi, r in zip(y, wc):
        worse = r["p_holm"] < 0.05 and r["only_method"] < r["only_control"]
        better = r["p_holm"] < 0.05 and not worse
        col = RED if worse else BLUE if better else GREY
        n_worse += worse; n_better += better; n_ns += not (worse or better)
        a_, b_ = 100 * r["k_hc_ctl"] / r["n_hc"], 100 * r["k_hc"] / r["n_hc"]
        lw = 2.0 if (worse or better) else 1.1
        ax.plot([a_, b_], [yi, yi], color=col, lw=lw, zorder=3, solid_capstyle="round")
        ax.plot(a_, yi, "o", mfc="white", mec=col, ms=4 if (worse or better) else 3.2, mew=1.1, zorder=4)
        ax.plot(b_, yi, "o", color=col, ms=4 if (worse or better) else 3.2, zorder=4)
    labels = [r["method"] + ("*" if not r["complete"] else "") for r in wc]
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.4)
    for tick, r in zip(ax.get_yticklabels(), wc):
        worse = r["p_holm"] < 0.05 and r["only_method"] < r["only_control"]
        if worse: tick.set_color(RED); tick.set_fontweight("bold")
    ax.set_xlabel("Correct on high-contrast cases (%)"); ax.set_xlim(0, 100)
    fig.suptitle(f"Most published methods don't beat their own backbone\n({n_worse}/{len(wc)} sig. worse, {n_better}/{len(wc)} sig. better)", fontsize=7.6, x=0.02, ha="left", y=0.995, fontweight="bold")
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=RED, lw=2, marker="o", ms=4, label="Significantly worse than control"),
               Line2D([0], [0], color=BLUE, lw=2, marker="o", ms=4, label="Significantly better"),
               Line2D([0], [0], color=GREY, lw=1.1, marker="o", ms=3.2, label="Not significant (Holm)")]
    ax.legend(handles=handles, frameon=False, fontsize=5.6, loc="lower right")
    fig.tight_layout(rect=(0, 0, 1, 0.955)); fig.savefig(FIG / "fig_audit_dumbbell.pdf"); plt.close(fig)
    # ---- supplement longtable
    def esc(s): return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")
    tex = [r"\begingroup\scriptsize\begin{longtable}{@{}p{.19\linewidth} p{.04\linewidth} p{.13\linewidth} p{.07\linewidth} r p{.16\linewidth} r r r@{}}", r"\caption{\textbf{All published-method runs} on ADS-Core (104 high-contrast cases; every method scores $0/104$ on near-background cases). $n$ in parentheses marks a partial run. Licence refers to the vendored repository; ``none'' means no LICENSE file, so the integration code is not redistributed. Only/ctl.: cases correct only for the method / only for the control (all 208 cases); $p_{\rm raw}$ is exact two-sided McNemar and $p_{\rm Holm}$ is corrected over the 22 matched-control comparisons. The forced-search V*/SEAL configuration is retained as a separate non-headline configuration.}\\", r"\toprule", r"Method & Year & Backbone & Licence & High-contrast & Control & Only m./ctl. & $p_{\rm raw}$ & $p_{\rm Holm}$ \\", r"\midrule", r"\endhead"]
    for r in rows:
        ci = wilson(r["k_hc"], r["n_hc"]); nn = "" if r["complete"] else f" ($n{{=}}{r['n_rows']}$)"
        p_holm = f"{r['p_holm']:.3g}" if "p_holm" in r else "--"
        tex.append(f"{esc(r['method'])}~\\cite{{{r['cite']}}}{nn} & {r['year']} & {esc(r['backbone'])} & {esc(r['license'])} & {r['k_hc']}/{r['n_hc']} & " + (f"{r['k_hc_ctl']} ({esc(r['control'])}) & {r['only_method']}/{r['only_control']} & {r['p']:.3g} & {p_holm} \\\\" if "control" in r else r" -- & -- & -- & -- \\"))
    tex += [r"\bottomrule", r"\end{longtable}\endgroup"]; (TAB / "table_audit_longtable.tex").write_text("\n".join(tex) + "\n")
    print(len(rows), "rows;", len(wc), "with control")

if __name__ == "__main__": main()
