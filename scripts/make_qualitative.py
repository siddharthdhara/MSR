"""Qualitative figures: (1) marker-condition grid with model answers; (2) dose-response crops. Cases are chosen by a stated rule, not cherry-picked
silently: first 3 cases (file order) with size 2 (4-px decoy), high contrast, distinct predicates, where Qwen2.5-VL-3B is CORRECT without a marker and STALE with the 6px box."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.marker_study import cases, render, build_conditions, PAD_SWEEP
ROOT = Path(__file__).resolve().parents[1]; FIG = ROOT / "paper" / "figures"
from scripts.figstyle import INK, RED, GREEN, apply as _apply_style
_apply_style(base=7.5)
MODELS = ["qwen25vl_3b", "internvl3_8b", "llavaov_0.5b"]; NAME = {"qwen25vl_3b": "Qwen2.5-VL-3B", "internvl3_8b": "InternVL3-8B", "llavaov_0.5b": "LLaVA-OV-0.5B", "qwen3vl_4b": "Qwen3-VL-4B"}
TAG = {"qwen25vl_3b": "Q", "internvl3_8b": "I", "llavaov_0.5b": "L", "qwen3vl_4b": "Q3"}; SYM = {"CORRECT": "\u2713", "STALE": "S", "OTHER": "?"}
SHOW = [("NONE", "No marker"), ("SENT_ONLY", "Sentence only"), ("ARROW_NEARBY", "Arrow"), ("THIN_BOX", "Box on edge"), ("BOX_UNLABELED", "Box, 6px gap"), ("ALL_BOX", "SAM3 marks"), ("PAD32", "Box, 32px gap")]

def main():
    D = {m: pd.read_json(ROOT / "results/raw/marker_study" / f"{m}.jsonl", lines=True).drop_duplicates("row_id").set_index("row_id") for m in MODELS if (ROOT / "results/raw/marker_study" / f"{m}.jsonl").exists()}
    dets = json.loads((ROOT / "results/raw/marker_study/sam3_dets.json").read_text()); q = D["qwen25vl_3b"]; picked = []; seen = set(); n_cand = n_total = 0
    for c in cases():
        if c["cname"] != "yellow_high_contrast" or c["size"] != 2: continue
        n_total += 1
        if q.loc[f"{c['rid']}#NONE"].outcome == "CORRECT" and q.loc[f"{c['rid']}#BOX_UNLABELED"].outcome == "STALE":
            n_cand += 1
            if c["pred"] not in seen and len(picked) < 3: picked.append(c); seen.add(c["pred"])
    print("candidate rule satisfied by", n_cand, "of", n_total, "size-2 high-contrast cases")
    (ROOT / "results" / "aggregated" / "fig1_stats.json").write_text(json.dumps({"n_cand": n_cand, "n_total": n_total, "frac_pct": round(100 * n_cand / n_total)}))
    fig, axs = plt.subplots(len(picked), len(SHOW), figsize=(7.2, 1.15 * len(picked) * 1.45 + 0.5))
    for i, c in enumerate(picked):
        img = render(c["scene"], c["rgb"]); conds = build_conditions(c, img, dets.get(c["rid"])); dec = c["scene"].objects[-1]
        for j, (k, lab) in enumerate(SHOW):
            ax = axs[i, j]; ax.imshow(conds[k][0]); ax.set_xticks([]); ax.set_yticks([])
            ins = ax.inset_axes([0.62, 0.0 if dec.cy < 256 else 0.62, 0.38, 0.38]) if False else ax.inset_axes([0.0, 0.62, 0.38, 0.38] if dec.cx > 256 else [0.62, 0.62, 0.38, 0.38])
            from PIL import ImageOps
            big = ImageOps.expand(conds[k][0], border=48, fill=(235, 235, 230)); ins.imshow(big.crop((dec.cx - 36 + 48, dec.cy - 36 + 48, dec.cx + 36 + 48, dec.cy + 36 + 48)).resize((216, 216), 0)); ins.set_xticks([]); ins.set_yticks([])
            for sp in ins.spines.values(): sp.set_edgecolor("#e34948"); sp.set_linewidth(0.8)
            for s in ax.spines.values(): s.set_linewidth(0.4)
            if i == 0: ax.set_title(lab, fontsize=7.2, fontweight="bold")
            ans = {m: D[m].loc[f"{c['rid']}#{k}"] for m in D if f"{c['rid']}#{k}" in D[m].index}
            xlab = ax.set_xlabel("  ".join(f"{TAG[m]}:{SYM[a.outcome]}" for m, a in ans.items()), fontsize=6, labelpad=2, fontweight="bold")
            xlab.set_color(GREEN if all(a.outcome == "CORRECT" for a in ans.values()) else RED if k != "NONE" else INK)
        axs[i, 0].set_ylabel(f"{c['pred']}\n(truth: yellow)", fontsize=6.5, fontweight="bold")
        cx, cy = dec.cx, dec.cy
        for j in range(len(SHOW)): axs[i, j].plot([cx], [cy], "none")
    fig.suptitle("A visible marker turns a correct answer into a stale one (green = correct, red = wrong)", fontsize=8.5, x=0.01, ha="left", fontweight="bold", y=1.0)
    fig.tight_layout(pad=0.3, h_pad=1.0, rect=(0, 0, 1, 0.95)); fig.savefig(FIG / "fig_qualitative_markers.pdf"); plt.close(fig)
    # dose-response crops
    c = picked[0]; img = render(c["scene"], c["rgb"]); conds = build_conditions(c, img, dets.get(c["rid"])); dec = c["scene"].objects[-1]
    fig, axs = plt.subplots(1, len(PAD_SWEEP) + 1, figsize=(7.2, 1.55)); half = 56
    for j, k in enumerate(["NONE"] + [f"PAD{g}" for g in PAD_SWEEP]):
        from PIL import ImageOps; im = ImageOps.expand(conds[k][0], border=half, fill=(235, 235, 230)).crop((dec.cx, dec.cy, dec.cx + 2 * half, dec.cy + 2 * half)).resize((224, 224), 0); axs[j].imshow(im); axs[j].set_xticks([]); axs[j].set_yticks([])
        axs[j].set_title("none" if k == "NONE" else f"gap {k[3:]} px", fontsize=6.5)
        axs[j].set_xlabel("  ".join(f"{TAG[m]}:{SYM[D[m].loc[c['rid'] + '#' + k].outcome]}" for m in D if f"{c['rid']}#{k}" in D[m].index), fontsize=5.5, labelpad=1.5)
    fig.tight_layout(pad=0.3); fig.savefig(FIG / "fig_qualitative_gap.pdf"); plt.close(fig)

if __name__ == "__main__": main()
