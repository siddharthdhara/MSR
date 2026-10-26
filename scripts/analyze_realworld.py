"""Real-image marker transfer analysis (3 datasets x models x 9 conditions) + fixed-pixel size study. Writes results/aggregated/realworld.json,
realworld_fixedpx.json, tables and figures (fig_realworld_transfer.pdf, fig_fixedpx_size.pdf)."""
from __future__ import annotations
import json, sys, glob, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
from scripts.figstyle import BLUE, ORANGE, AQUA, VIOLET, INK, GRID, GREY, YEL, PINK, RED, apply as _apply_style, style_axis
_apply_style()
NAME = {"qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B", "qwen25vl_7b": "Qwen2.5-VL-7B", "internvl3_8b": "InternVL3-8B", "llavaov_7b": "LLaVA-OV-7B"}
DS = {"vstarbench": "V*Bench", "treebench": "TreeBench", "coco_smallcolor": "COCO-SmallColor"}
CONDS = ["NONE", "SENT_ONLY", "BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW", "TEXT_COORD", "DUAL_VIEW", "CROP"]
LAB = {"NONE": "None", "SENT_ONLY": "Sentence", "BOX_ON": "Box on edge", "BOX_PAD": "Box, gap", "BOX_TOKENGAP": "Box, 2-cell gap", "ARROW": "Arrow", "TEXT_COORD": "Text coords", "DUAL_VIEW": "Dual view", "CROP": "Oracle crop"}

def load(ds, m, root="realworld"):
    p = RAW / root / ds / f"{m}.jsonl"
    return pd.read_json(p, lines=True).drop_duplicates("row_id") if p.exists() else None

def main():
    R = {}
    for ds in DS:
        R[ds] = {}
        for m in NAME:
            d = load(ds, m)
            if d is None: continue
            P = d.pivot(index="qid", columns="condition", values="correct"); P = P.dropna(); n = len(P)
            if n < (0.97 * (191 if ds == "vstarbench" else 405 if ds == "treebench" else 600)): continue
            R[ds][m] = {"n": n, "rates": {}, "tests": {}}
            for c in CONDS:
                if c in P: k = int(P[c].sum()); lo, hi = wilson(k, n); R[ds][m]["rates"][c] = {"k": k, "rate": k / n, "ci": [lo, hi]}
            ps = {}
            for c in CONDS[1:]:
                if c in P: oa, ob, p = mcnemar(P[c].astype(bool), P["NONE"].astype(bool)); R[ds][m]["tests"][c] = {"only_cond": oa, "only_none": ob, "p": p}; ps[c] = p
            for k, v in holm(ps).items(): R[ds][m]["tests"][k]["p_holm"] = v
            # by target-size tertile (min side px)
            a = d[d.condition == "NONE"].set_index("qid").target_min_side_px; t = pd.qcut(a, 3, labels=["small", "mid", "large"], duplicates="drop"); R[ds][m]["by_size"] = {}
            for lab in t.cat.categories:
                Q = P.loc[t[t == lab].index.intersection(P.index)]; R[ds][m]["by_size"][lab] = {"n": len(Q), "min_side_median_px": float(a[t == lab].median()), **{c: float(Q[c].mean()) for c in CONDS if c in Q}}
    (AGG / "realworld.json").write_text(json.dumps(R, indent=1, default=float))
    # table: delta vs none per dataset (mean over models) for key conditions
    cols = ["SENT_ONLY", "BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW", "TEXT_COORD", "DUAL_VIEW", "CROP"]
    tex = [r"\begin{tabular}{llc" + "c" * len(cols) + "}", r"\toprule", "Dataset & Model & None & " + " & ".join(f"\\rotatebox{{60}}{{{LAB[c]}}}" for c in cols) + r" \\", r"\midrule"]
    for ds in DS:
        for i, m in enumerate(R[ds]):
            r = R[ds][m]; cells = []
            for c in cols:
                x = r["rates"].get(c); t = r["tests"].get(c)
                cells.append("--" if x is None else f"{100*(x['rate']-r['rates']['NONE']['rate']):+.1f}" + (r"$^{*}$" if t and t.get("p_holm", 1) < 0.05 else ""))
            tex.append(f"{DS[ds] if i == 0 else ''} & {NAME[m]} & {100*r['rates']['NONE']['rate']:.1f} & " + " & ".join(cells) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"; tex.append(r"\end{tabular}"); (TAB / "table_realworld.tex").write_text("\n".join(tex) + "\n")
    # figure: delta by condition per dataset, models as dots
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.15), sharey=True); colm = {"qwen25vl_3b": BLUE, "qwen3vl_4b": ORANGE, "qwen25vl_7b": AQUA, "internvl3_8b": VIOLET, "llavaov_7b": YEL}; cs = ["BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW", "TEXT_COORD", "DUAL_VIEW"]
    for ax, ds in zip(axs, DS):
        style_axis(ax)
        for m, r in R[ds].items():
            dl = [100 * (r["rates"][c]["rate"] - r["rates"]["NONE"]["rate"]) for c in cs]
            ax.plot(range(len(cs)), dl, "-o", ms=4.5, lw=0.9, alpha=0.9, color=colm[m], label=NAME[m], zorder=3, mec="white", mew=0.4)
        ax.axhline(0, color=INK, lw=1.1, zorder=2)
        ylo, yhi = ax.get_ylim(); ax.axhspan(ylo, 0, color=RED, alpha=0.06, lw=0, zorder=0); ax.set_ylim(ylo, yhi)
        ax.set_xticks(range(len(cs))); ax.set_xticklabels([LAB[c] for c in cs], rotation=40, ha="right", fontsize=6.8)
        ax.set_title(DS[ds], fontsize=8.6, fontweight="bold")
    axs[0].set_ylabel("Accuracy change vs.\\ no marker (pp)")
    axs[0].legend(frameon=False, fontsize=5.8, loc="lower right")
    fig.suptitle("Visual markers transfer their failure mode from synthetic to real photos", fontsize=8.0, x=0.14, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0.012, 0, 1, 0.88)); fig.savefig(FIG / "fig_realworld_transfer.pdf"); plt.close(fig)
    # -------- fixed-pixel study: accuracy change vs target min side (px) at fixed marker geometry
    F = {}; rows = []
    for ds in DS:
        for m in NAME:
            d = load(ds, m, "realworld_fixedpx")
            if d is not None: rows.append(d.assign(model=m))
    if rows:
        A = pd.concat(rows); A["bin"] = pd.cut(A.target_min_side_px, [0, 8, 16, 32, 64, 128, 4000], labels=["<8", "8-16", "16-32", "32-64", "64-128", ">128"])
        for cnd in ["BOX_ON", "BOX_PAD6", "ARROW", "TEXT_COORD"]:
            for (ds, m), g in A.groupby(["dataset", "model"]):
                P = g.pivot_table(index=["qid", "res"], columns="condition", values="correct").dropna(); mins = g[g.condition == "NONE"].set_index(["qid", "res"]).target_min_side_px.reindex(P.index); b = pd.cut(mins, [0, 8, 16, 32, 64, 128, 4000], labels=["<8", "8-16", "16-32", "32-64", "64-128", ">128"])
                for lab in b.cat.categories:
                    sel = P[b == lab]
                    if len(sel) >= 15: F.setdefault(cnd, {}).setdefault(f"{ds}|{m}", {})[lab] = {"n": len(sel), "delta_pp": float(100 * (sel[cnd].mean() - sel["NONE"].mean())), "none_acc": float(sel["NONE"].mean())}
        (AGG / "realworld_fixedpx.json").write_text(json.dumps(F, indent=1, default=float))
        fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.15), sharey=True); labs = ["<8", "8-16", "16-32", "32-64", "64-128", ">128"]
        for ax, ds in zip(axs, DS):
            style_axis(ax)
            for m in NAME:
                key = f"{ds}|{m}"; y = [F.get("BOX_ON", {}).get(key, {}).get(l, {}).get("delta_pp", np.nan) for l in labs]
                if np.isfinite(y).any(): ax.plot(range(len(labs)), y, "-o", ms=4, lw=1.3, color=colm[m], label=NAME[m], zorder=3, mec="white", mew=0.4)
            ax.axhline(0, color=INK, lw=1.1, zorder=2)
            ylo, yhi = ax.get_ylim(); ax.axhspan(ylo, 0, color=RED, alpha=0.06, lw=0, zorder=0); ax.set_ylim(ylo, yhi)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=6.8)
            ax.set_xlabel("Target min side (px)"); ax.set_title(DS[ds], fontsize=8.6, fontweight="bold")
        axs[0].set_ylabel("Edge box vs.\\ none, accuracy change (pp)"); axs[0].legend(frameon=False, fontsize=5.8)
        fig.suptitle("The smallest real-world targets lose the most accuracy when boxed", fontsize=8.0, x=0.14, ha="left", fontweight="bold")
        fig.tight_layout(rect=(0.012, 0, 1, 0.88)); fig.savefig(FIG / "fig_fixedpx_size.pdf"); plt.close(fig)
    print({ds: list(R[ds]) for ds in DS}, list(F.get("BOX_PAD6", {}))[:6])

if __name__ == "__main__": main()
