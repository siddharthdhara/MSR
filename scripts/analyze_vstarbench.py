"""Aggregate results/raw/vstarbench/*.jsonl (A18: real-image transfer of the marker effect) -> JSON, table, figure."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, holm, pct_tex, fmt_p
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "vstarbench"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
from scripts.figstyle import BLUE, ORANGE, AQUA, VIOLET, INK, GRID, GREY, RED, apply as _apply_style, style_axis
_apply_style()
NAME = {"qwen25vl_3b": "Qwen2.5-VL-3B", "qwen3vl_4b": "Qwen3-VL-4B", "qwen25vl_7b": "Qwen2.5-VL-7B", "internvl3_8b": "InternVL3-8B", "llavaov_7b": "LLaVA-OV-7B"}
CONDS = [("NONE", "No marker"), ("ARROW", "Arrow"), ("BOX_PAD", "Box, gap"), ("BOX_ON", "Box on edge"), ("CROP", "Oracle crop")]
COL = {"NONE": INK, "ARROW": BLUE, "BOX_PAD": ORANGE, "BOX_ON": RED, "CROP": AQUA}

def main():
    R = {}; tests = {}
    for m in NAME:
        p = RAW / f"{m}.jsonl"
        if not p.exists(): continue
        d = pd.read_json(p, lines=True).drop_duplicates("row_id"); d = d.groupby("qid").filter(lambda g: len(g) == 5)
        if d.empty: continue
        P = d.pivot(index="qid", columns="condition", values="correct").astype(bool); R[m] = {}; tests[m] = {}
        for sub, ix in (("all", P.index), ("direct_attributes", d[d.category == "direct_attributes"].qid.unique()), ("relative_position", d[d.category == "relative_position"].qid.unique())):
            Q = P.loc[[i for i in P.index if i in set(ix)]]; R[m][sub] = {}
            for c, _ in CONDS:
                k, n = int(Q[c].sum()), len(Q); lo, hi = wilson(k, n); R[m][sub][c] = {"k": k, "n": n, "rate": k / n, "ci": [lo, hi]}
            if sub == "all":
                for c, _ in CONDS[1:]:
                    oa, ob, pv = mcnemar(Q[c], Q["NONE"]); tests[m][f"{c} vs NONE"] = {"only_cond": oa, "only_none": ob, "p": pv}
                hp = holm({k: v["p"] for k, v in tests[m].items()}); [tests[m][k].__setitem__("p_holm", v) for k, v in hp.items()]
        # by target size tertile (all categories)
        a = d[d.condition == "NONE"].set_index("qid").target_area_frac; t = pd.qcut(a, 3, labels=["small", "medium", "large"]); R[m]["by_size"] = {}
        for lab in ["small", "medium", "large"]:
            Q = P.loc[t[t == lab].index]; R[m]["by_size"][lab] = {c: float(Q[c].mean()) for c, _ in CONDS} | {"n": len(Q)}
    (AGG / "vstarbench_transfer.json").write_text(json.dumps({"rates": R, "tests": tests}, indent=1, default=float))
    tex = [r"\begin{tabular}{l" + "c" * len(CONDS) + "}", r"\toprule", "Model & " + " & ".join(l for _, l in CONDS) + r" \\", r"\midrule"]
    for m in R:
        cells = []
        for c, _ in CONDS:
            r = R[m]["all"][c]; sig = r"$^{*}$" if c != "NONE" and tests[m][f"{c} vs NONE"].get("p_holm", 1.0) < 0.05 else ""
            cells.append(f"{r['rate']*100:.1f}{sig}")
        tex.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_vstarbench_transfer.tex").write_text("\n".join(tex) + "\n")
    if R:
        fig, ax = plt.subplots(figsize=(4.6, 0.62 * len(R) + 1.2)); style_axis(ax, grid_axis="x"); ys = np.arange(len(R))[::-1]
        for j, (c, l) in enumerate(CONDS):
            for yi, m in zip(ys, R):
                r = R[m]["all"][c]; off = (j - 2) * 0.14
                is_hero = c == "BOX_ON"
                ax.plot([100 * r["ci"][0], 100 * r["ci"][1]], [yi + off] * 2, color=COL[c], lw=1.6 if is_hero else 1.0, zorder=3 if is_hero else 2)
                ax.plot(100 * r["rate"], yi + off, "o", color=COL[c], ms=4.2 if is_hero else 3.2, label=l if yi == ys[0] else None, zorder=4, mec="white", mew=0.3)
        ax.set_yticks(ys); ax.set_yticklabels([NAME[m] for m in R], fontsize=7.4)
        ax.set_xlabel("V*Bench accuracy (%)")
        ax.set_title("On real photos, an on-edge box is the only condition\nthat consistently costs accuracy", fontsize=8.4, loc="left", pad=36)
        leg = ax.legend(frameon=False, fontsize=6.2, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        for txt, (c, _) in zip(leg.get_texts(), CONDS):
            if c == "BOX_ON": txt.set_color(RED); txt.set_fontweight("bold")
        fig.tight_layout(); fig.savefig(FIG / "fig_vstarbench_transfer.pdf"); plt.close(fig)
    print({m: {c: round(R[m]["all"][c]["rate"], 3) for c, _ in CONDS} for m in R})

if __name__ == "__main__": main()
