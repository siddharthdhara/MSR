"""ADS-Scale analysis: per-model stratified rates, scene-paired tests (Holm), GEE logistic geometry model, mitigation recovery, figures."""
from __future__ import annotations
import json, sys, glob, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "adsscale"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
from scripts.figstyle import BLUE, ORANGE, AQUA, VIOLET, INK, GRID, GREY, YEL, PINK, RED, apply as _apply_style, style_axis
_apply_style()
NAME = {"llavaov_0.5b": "LLaVA-OV-0.5B", "smolvlm2_2b": "SmolVLM2-2.2B", "internvl3_2b": "InternVL3-2B", "qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B", "qwen25vl_7b": "Qwen2.5-VL-7B", "llavaov_7b": "LLaVA-OV-7B", "internvl3_8b": "InternVL3-8B", "qwen3vl_8b": "Qwen3-VL-8B"}
CONDS = ["NONE", "SENT_ONLY", "THIN_BOX", "BOX6", "PAD16", "PAD32", "ARROW", "ALL_BOX_ORACLE", "TEXT_COORD", "DUAL_VIEW"]
LAB = {"NONE": "No marker", "SENT_ONLY": "Sentence only", "THIN_BOX": "Box on edge", "BOX6": "Box, 6px gap", "PAD16": "Box, 16px gap", "PAD32": "Box, 32px gap", "ARROW": "Arrow", "ALL_BOX_ORACLE": "Boxes on all", "TEXT_COORD": "Text coordinates", "DUAL_VIEW": "Dual view"}
COL = {"NONE": INK, "SENT_ONLY": GREY, "THIN_BOX": VIOLET, "BOX6": RED, "PAD16": YEL, "PAD32": PINK, "ARROW": BLUE, "ALL_BOX_ORACLE": "#e34948", "TEXT_COORD": AQUA, "DUAL_VIEW": "#008300"}
STRATA = {"tiny (2-4 px)": [1, 2], "small (6-8 px)": [3, 4], "medium (12-16 px)": [6, 8]}
rng = np.random.default_rng(0)

def load():
    out = {}
    for f in sorted(glob.glob(str(RAW / "*.jsonl"))):
        m = os.path.basename(f)[:-6]
        if m in NAME and os.path.getsize(f):
            d = pd.read_json(f, lines=True).drop_duplicates("row_id"); d["c"] = (d.outcome == "CORRECT").astype(int); out[m] = d
    return out

def cluster_boot(P, B=1000):
    """P: scenes x conditions 0/1 matrix per scene (already averaged over models); returns bootstrap CI of column means"""
    idx = rng.integers(0, len(P), (B, len(P))); return np.percentile(P.values[idx].mean(1), [2.5, 97.5], axis=0)

def main():
    D = load(); models = [m for m in NAME if m in D and D[m].scene.nunique() >= 600]; R = {"models": models, "per_model": {}}; full = list(models)
    for m in models:
        d = D[m]; P = d.pivot(index="scene", columns="condition", values="c"); size = d.drop_duplicates("scene").set_index("scene").decoy_size_px; R["per_model"][m] = {}
        for sname, ss in STRATA.items():
            Q = P[size.reindex(P.index).isin(ss)].dropna(); R["per_model"][m][sname] = {"n_scenes": len(Q), "rates": {}, "tests": {}}
            for c in CONDS:
                if c in Q: k = int(Q[c].sum()); lo, hi = wilson(k, len(Q)); R["per_model"][m][sname]["rates"][c] = {"k": k, "rate": k / len(Q), "ci": [lo, hi]}
            ps = {}
            for c in CONDS[1:]:
                if c in Q and "NONE" in Q: a, b = Q[c].astype(bool), Q["NONE"].astype(bool); oa, ob, p = mcnemar(a, b); R["per_model"][m][sname]["tests"][f"{c} vs NONE"] = {"only_cond": oa, "only_none": ob, "p": p}; ps[f"{c} vs NONE"] = p
            for k, v in holm(ps).items(): R["per_model"][m][sname]["tests"][k]["p_holm"] = v
    # ---- pooled over models: accuracy vs decoy diameter per condition (scene-level mean over models, cluster bootstrap over scenes)
    if full:
        sizes = sorted(D[full[0]].decoy_size_px.unique()); curves = {}
        for c in CONDS:
            M = pd.concat([D[m][D[m].condition == c].set_index("scene").c.rename(m) for m in full], axis=1); sz = D[full[0]].drop_duplicates("scene").set_index("scene").decoy_size_px.reindex(M.index)
            curves[c] = {int(s): [float(M[sz == s].mean().mean())] + [float(x) for x in cluster_boot(M[sz == s].mean(1).to_frame())[:, 0]] for s in sizes}
        R["curves_pooled_models"] = curves
        fig, ax = plt.subplots(figsize=(3.4, 2.5))
        style_axis(ax)
        order = ["NONE", "BOX6", "THIN_BOX", "ARROW", "PAD32", "TEXT_COORD", "DUAL_VIEW"]
        for c in order:
            y = [100 * curves[c][s][0] for s in sizes]
            is_hero = c in ("NONE", "BOX6")
            ax.plot([2 * s for s in sizes], y, "-o", ms=4.2 if is_hero else 3.0, lw=2.2 if is_hero else 1.2,
                    color=COL[c], label=LAB[c], zorder=5 if is_hero else 3,
                    mec="white", mew=0.5, alpha=1.0 if is_hero else 0.85)
            if is_hero:
                ax.fill_between([2 * s for s in sizes], [100 * curves[c][s][1] for s in sizes], [100 * curves[c][s][2] for s in sizes], color=COL[c], alpha=0.16, lw=0, zorder=2)
        xs_full = [2 * s for s in sizes]
        gap = 100 * (curves["NONE"][sizes[0]][0] - curves["BOX6"][sizes[0]][0])
        ax.annotate(f"$-${gap:.0f} pp\nwith a marker", xy=(xs_full[0] + 0.25, 0.5 * (100 * curves["BOX6"][sizes[0]][0] + 100 * curves["NONE"][sizes[0]][0])),
                    xytext=(xs_full[0] + 1.6, 55), fontsize=6.6, color=RED, fontweight="bold",
                    ha="left", va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
        ax.set_xlabel("Decoy diameter (px)"); ax.set_ylabel("Correct, mean over %d VLMs (%%)" % len(full)); ax.set_ylim(0, 100)
        ax.set_title("A visible marker makes tiny decoys\nharder to find, not easier", fontsize=7.8, loc="left", pad=6)
        legend_ = ax.legend(frameon=False, fontsize=5.8, loc="lower right", ncol=2, handlelength=1.5, columnspacing=0.8)
        for txt, c in zip(legend_.get_texts(), order):
            if c == "BOX6": txt.set_color(RED); txt.set_fontweight("bold")
        fig.tight_layout(); fig.savefig(FIG / "fig_adsscale_size_curves.pdf"); plt.close(fig)
    # ---- heatmap per model x condition (tiny stratum) and medium
    for sname, tag in (("tiny (2-4 px)", "tiny"), ("medium (12-16 px)", "medium")):
        M = np.array([[100 * R["per_model"][m][sname]["rates"].get(c, {"rate": np.nan})["rate"] for c in CONDS] for m in models]); fig, ax = plt.subplots(figsize=(6.4, 0.34 * len(models) + 1.2))
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto"); ax.set_xticks(range(len(CONDS))); ax.set_xticklabels([LAB[c] for c in CONDS], rotation=35, ha="right"); ax.set_yticks(range(len(models))); ax.set_yticklabels([NAME[m] for m in models])
        for i in range(len(models)):
            for j in range(len(CONDS)):
                if np.isfinite(M[i, j]):
                    t = R["per_model"][models[i]][sname]["tests"].get(f"{CONDS[j]} vs NONE"); star = "*" if t and t.get("p_holm", 1) < 0.05 and CONDS[j] != "NONE" else ""
                    ax.text(j, i, f"{M[i,j]:.0f}{star}", ha="center", va="center", fontsize=6.2, color="white" if M[i, j] > 60 else INK)
        for s_ in ax.spines.values(): s_.set_visible(False)
        fig.tight_layout(); fig.savefig(FIG / f"fig_adsscale_heat_{tag}.pdf"); plt.close(fig)
    # ---- GEE logistic: correct ~ condition * log2(diam) (+ model FE), cluster = scene (all models pooled)
    try:
        import statsmodels.api as sm, statsmodels.formula.api as smf
        rows = pd.concat([D[m].assign(model=m) for m in full]); rows = rows[rows.condition.isin(["NONE", "BOX6", "THIN_BOX", "ARROW", "PAD32", "TEXT_COORD", "DUAL_VIEW"])].copy(); rows["ld"] = np.log2(rows.decoy_diam_px) - 2
        gee = smf.gee("c ~ C(condition, Treatment('NONE')) * ld + C(model)", groups="scene", data=rows, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        tab = pd.DataFrame({"coef": gee.params, "se": gee.bse, "p": gee.pvalues}); R["gee"] = {k: {"coef": float(v.coef), "se": float(v.se), "p": float(v.p)} for k, v in tab.iterrows() if "model" not in k}
        tex = [r"\begin{tabular}{lrrr}", r"\toprule", r"Term & $\beta$ & SE & $p$ \\", r"\midrule"]
        for k, v in R["gee"].items():
            nm = k.replace("C(condition, Treatment('NONE'))[T.", "").replace("]", "").replace(":ld", r" $\times$ log$_2$ diam").replace("_", r"\_")
            tex.append(f"{nm} & {v['coef']:.2f} & {v['se']:.2f} & {v['p']:.1e} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_adsscale_gee.tex").write_text("\n".join(tex) + "\n")
    except Exception as e: R["gee_error"] = repr(e)
    # ---- mitigation recovery on tiny stratum: (acc_c - acc_BOX6) / (acc_NONE - acc_BOX6), mean over models
    rec = {}
    for c in ["PAD16", "PAD32", "ARROW", "TEXT_COORD", "DUAL_VIEW", "THIN_BOX", "ALL_BOX_ORACLE"]:
        v = []
        for m in models:
            r = R["per_model"][m]["tiny (2-4 px)"]["rates"]
            if all(k in r for k in ("NONE", "BOX6", c)) and r["NONE"]["rate"] - r["BOX6"]["rate"] > 0.1: v.append((r[c]["rate"] - r["BOX6"]["rate"]) / (r["NONE"]["rate"] - r["BOX6"]["rate"]))
        rec[c] = {"median": float(np.median(v)) if v else None, "n_models": len(v), "values": [float(x) for x in v]}
    R["recovery_tiny"] = rec
    tex = [r"\begin{tabular}{lccc}", r"\toprule", r"Condition & Recovery (median) & Models $>$ unmarked & Mean acc.\\ (\%) \\", r"\midrule"]
    for c in ["THIN_BOX", "ALL_BOX_ORACLE", "PAD16", "PAD32", "ARROW", "DUAL_VIEW", "TEXT_COORD"]:
        v = rec[c]; nb = sum(R["per_model"][m]["tiny (2-4 px)"]["rates"][c]["rate"] > R["per_model"][m]["tiny (2-4 px)"]["rates"]["NONE"]["rate"] for m in models if c in R["per_model"][m]["tiny (2-4 px)"]["rates"])
        mean = np.mean([100 * R["per_model"][m]["tiny (2-4 px)"]["rates"][c]["rate"] for m in models]); tex.append(f"{LAB[c]} & {v['median']*100:.0f}\\% ($n{{=}}{v['n_models']}$) & {nb}/{len(models)} & {mean:.0f} \\\\" if v["median"] is not None else f"{LAB[c]} & -- & {nb}/{len(models)} & {mean:.0f} \\\\")
    mn = np.mean([100 * R["per_model"][m]["tiny (2-4 px)"]["rates"]["NONE"]["rate"] for m in models]); mb = np.mean([100 * R["per_model"][m]["tiny (2-4 px)"]["rates"]["BOX6"]["rate"] for m in models])
    tex += [r"\midrule", f"No marker / Box 6 px & -- & -- & {mn:.0f} / {mb:.0f} \\\\", r"\bottomrule", r"\end{tabular}"]; (TAB / "table_fixes.tex").write_text("\n".join(tex) + "\n")
    # failure modes on tiny decoys: correct / stale / marker-colour answer / other
    import re as _re
    MARKW = _re.compile(r"magenta|pink|purple|violet|fuchsia"); FM = {}
    for m in models:
        d = D[m]; tiny_sc = d[(d.decoy_size_px <= 2)].scene.unique(); FM[m] = {}
        for cnd in ("NONE", "BOX6", "THIN_BOX", "ARROW"):
            g = d[(d.condition == cnd) & d.scene.isin(tiny_sc)]; mk = g.answer.str.lower().str.contains(MARKW) & (g.outcome != "CORRECT")
            FM[m][cnd] = {"correct": float((g.outcome == "CORRECT").mean()), "stale": float(((g.outcome == "STALE") & ~mk).mean()), "marker": float(mk.mean()), "other": float(((g.outcome == "OTHER") & ~mk).mean()), "n": int(len(g))}
    R["failure_modes"] = FM
    models_sorted = sorted(models, key=lambda m: FM[m]["BOX6"]["correct"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); w = 0.38; xs = np.arange(len(models_sorted))
    cols_fm = {"correct": BLUE, "stale": ORANGE, "marker": RED, "other": GREY}
    style_axis(ax)
    for k, (cnd, off) in enumerate((("NONE", -w / 2 - 0.02), ("BOX6", w / 2 + 0.02))):
        bottom = np.zeros(len(models_sorted))
        for cat in ("correct", "stale", "marker", "other"):
            v = np.array([100 * FM[m][cnd][cat] for m in models_sorted])
            ax.bar(xs + off, v, w, bottom=bottom, color=cols_fm[cat], edgecolor="white", lw=0.5,
                   label=({"correct": "Correct", "stale": "Stale answer", "marker": "Names marker colour", "other": "Other"}[cat] if k == 0 else None),
                   zorder=3)
            bottom += v
        ax.text(xs[-1] + off, 103, "no\nmarker" if cnd == "NONE" else "6px\nbox", ha="center", va="bottom", fontsize=5.4,
                color=RED if cnd == "BOX6" else INK, fontweight="bold" if cnd == "BOX6" else "normal", linespacing=0.9)
    ax.set_xticks(xs); ax.set_xticklabels([NAME[m] for m in models_sorted], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("Answers on 4-px decoys (%)"); ax.set_ylim(0, 112)
    fig.suptitle("Marking the search region makes models describe the marker, not the hidden object", fontsize=8.8, x=0.01, ha="left", y=0.995)
    ax.legend(frameon=False, fontsize=6.6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(FIG / "fig_failure_modes.pdf"); plt.close(fig)
    # gap extension (tiny scenes only)
    EXT = {}; ec = ["NONE", "BOX6", "PAD32", "PAD48", "PAD64", "PAD96", "ARROW40", "CORNERS64"]
    for f in sorted(glob.glob(str(ROOT / "results/raw/adsscale_ext/*.jsonl"))):
        m = os.path.basename(f)[:-6]
        if m not in NAME or not os.path.getsize(f): continue
        d = pd.read_json(f, lines=True).drop_duplicates("row_id"); d["c"] = (d.outcome == "CORRECT").astype(int); P_ = d.pivot(index="scene", columns="condition", values="c").dropna()
        if len(P_) < 190: continue
        EXT[m] = {c: float(P_[c].mean()) for c in ec if c in P_}; EXT[m]["n_scenes"] = int(len(P_))
    R["gap_extension"] = EXT
    if EXT:
        tex = [r"\begin{tabular}{l" + "c" * len(ec) + "}", r"\toprule", "Model & " + " & ".join(f"\\rotatebox{{60}}{{{x}}}" for x in ["None", "Box 6", "Box 32", "Box 48", "Box 64", "Box 96", "Arrow 40", "Corners 64"]) + r" \\", r"\midrule"]
        for m in EXT: tex.append(f"{NAME[m]} & " + " & ".join(f"{100*EXT[m][c]:.0f}" if c in EXT[m] else "--" for c in ec) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_gapext.tex").write_text("\n".join(tex) + "\n")
    (AGG / "adsscale.json").write_text(json.dumps(R, indent=1, default=float))
    tex = [r"\begin{tabular}{l" + "c" * len(CONDS) + "}", r"\toprule", "Model & " + " & ".join(f"\\rotatebox{{60}}{{{LAB[c]}}}" for c in CONDS) + r" \\", r"\midrule"]
    for m in models:
        cells = []
        for c in CONDS:
            r = R["per_model"][m]["tiny (2-4 px)"]["rates"].get(c); t = R["per_model"][m]["tiny (2-4 px)"]["tests"].get(f"{c} vs NONE")
            cells.append("--" if r is None else f"{100*r['rate']:.0f}" + (r"$^{*}$" if t and t.get("p_holm", 1) < 0.05 else ""))
        tex.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_adsscale_tiny.tex").write_text("\n".join(tex) + "\n")
    print({m: int(D[m].scene.nunique()) for m in models}); print(json.dumps(R["recovery_tiny"], default=float)[:400])

if __name__ == "__main__": main()
