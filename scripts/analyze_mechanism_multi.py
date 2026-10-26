"""Cross-architecture activation analysis summary (Qwen2.5-VL-3B, Qwen3-VL-4B, InternVL3-8B): margins by decoy size, logit-lens, patching curves for the
4-px decoys, mapping controls, vision-token shift and probe. Writes results/aggregated/mechanism_multi.json, results/tables/table_mechanism_margins.tex,
paper/figures/fig_mechanism_multi.pdf. Note: the Qwen2.5-VL-3B logit lens applied the final norm twice at the last layer; its last lens point is replaced by the true final margin."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "mechanism"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
from scripts.figstyle import BLUE, ORANGE, VIOLET, INK, GRID, RED, apply as _apply_style, style_axis
_apply_style()
MODELS = [("qwen25vl_3b", "qwen25vl_3b_mech.pkl", "vision_feats.npz", "Qwen2.5-VL-3B", 36, 504 / 512), ("qwen3vl_4b", "qwen3vl_4b_mech.pkl", "qwen3vl_4b_vision_feats.npz", "Qwen3-VL-4B", 36, 1.0), ("internvl3_8b", "internvl3_8b_mech.pkl", "internvl3_8b_vision_feats.npz", "InternVL3-8B", 28, 1.0)]
CONDS = [("CLEAN", "No marker", INK), ("BOX", "Box (6 px gap)", ORANGE), ("THIN_BOX", "Box on edge", VIOLET), ("ARROW", "Arrow", BLUE)]
PL35 = list(range(0, 36, 2)) + [35]; rng = np.random.default_rng(0)

def boot(x, f=np.mean, B=1500):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x))); v = f(x[idx], axis=1); return [float(f(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def main():
    out = {}; fig, axs = plt.subplots(len(MODELS), 3, figsize=(7.2, 1.3 * len(MODELS) + 0.15), squeeze=False)
    for mi, (key, pk, nz, name, nlayer, s) in enumerate(MODELS):
        rows = pickle.load(open(RAW / pk, "rb")); hc = [r for r in rows if r["color"] == "yellow_high_contrast"]; out[key] = {"name": name, "n_high_contrast": len(hc), "by_size": {}}
        for sz in (2, 8):
            h = [r for r in hc if r["size"] == sz]; mg = {c: boot([r[f"{c}/margin"] for r in h]) for c, _, _ in CONDS}
            pr = {c: float(np.mean([r[f"{c}/pred_yellow"] for r in h])) for c, _, _ in CONDS}; out[key]["by_size"][sz] = {"n": len(h), "margin": mg, "pred_yellow": pr}
        h2 = [r for r in hc if r["size"] == 2]; pl = rows[0].get("patch_layers", PL35); out[key]["patch_layers"] = pl
        lens = {}
        for c, _, _ in CONDS:
            A = np.stack([r[f"{c}/lens"] for r in h2]).astype(float); A[:, -1] = [r[f"{c}/margin"] for r in h2] if key == "qwen25vl_3b" else A[:, -1]; lens[c] = np.array([boot(A[:, j]) for j in range(A.shape[1])])
        x = np.arange(1, lens["CLEAN"].shape[0] + 1)
        for c, lab, col in CONDS: axs[mi, 0].plot(x, lens[c][:, 0], color=col, lw=1.2, label=lab); axs[mi, 0].fill_between(x, lens[c][:, 1], lens[c][:, 2], color=col, alpha=0.12, lw=0)
        axs[mi, 0].axhline(0, color=GRID, lw=0.6); axs[mi, 0].set_ylabel(f"{name}\nlog-odds"); axs[mi, 0].set_xlabel("Layer")
        res = {}
        for c, lab, col in CONDS[1:]:
            use = [r for r in h2 if r["CLEAN/margin"] - r[f"{c}/margin"] > 1.0]
            if len(use) < 5: continue
            den = np.array([r["CLEAN/margin"] - r[f"{c}/margin"] for r in use]); rest = np.stack([r[f"{c}/patch_restore"] - r[f"{c}/margin"] for r in use]) / den[:, None]; cor = np.stack([r["CLEAN/margin"] - r[f"{c}/patch_corrupt"] for r in use]) / den[:, None]
            R_ = np.array([boot(rest[:, j], np.median) for j in range(rest.shape[1])]); C_ = np.array([boot(cor[:, j], np.median) for j in range(cor.shape[1])]); res[c] = {"n_used": len(use), "restore": R_[:, 0].tolist(), "corrupt": C_[:, 0].tolist()}
            xs = np.arange(len(pl)); axs[mi, 1].plot(xs, R_[:, 0], color=col, lw=1.2); axs[mi, 1].fill_between(xs, R_[:, 1], R_[:, 2], color=col, alpha=0.12, lw=0); axs[mi, 2].plot(xs, C_[:, 0], color=col, lw=1.2); axs[mi, 2].fill_between(xs, C_[:, 1], C_[:, 2], color=col, alpha=0.12, lw=0)
        out[key]["patching"] = res
        for k in (1, 2):
            axs[mi, k].set_xticks(range(0, len(pl), 3)); axs[mi, k].set_xticklabels([pl[i] for i in range(0, len(pl), 3)]); axs[mi, k].set_xlabel("Patched layer"); axs[mi, k].set_ylim(-0.3, 1.3); axs[mi, k].axhline(0, color=GRID, lw=0.6); axs[mi, k].axhline(1, color=GRID, lw=0.6)
        if "BOX/patch_restore_randfar" in rows[0]:
            use = [r for r in h2 if r["CLEAN/margin"] - r["BOX/margin"] > 1.0]; out[key]["random_far_restore_mean_abs_shift"] = float(np.mean([np.abs(r["BOX/patch_restore_randfar"] - r["BOX/margin"]).mean() for r in use])) if use else None
        # vision-token shift (BOX, ARROW) for 4-px decoys
        F = np.load(RAW / nz); idx = [i for i, r in enumerate(rows) if r["color"] == "yellow_high_contrast" and r["size"] == 2]; sh = {}
        for c in ("BOX", "ARROW"):
            v = []
            for i in idx:
                t = int(np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]); a = F["CLEAN"][i][t].astype(np.float32); b = F[c][i][t].astype(np.float32); v.append(np.linalg.norm(b - a) / np.linalg.norm(a))
            sh[c] = boot(v)
        out[key]["vision_token_relative_shift_4px"] = sh
    axs[0, 0].set_title("(a) Logit lens, 4-px decoys", fontsize=8); axs[0, 1].set_title("(b) Restoration by patching", fontsize=8); axs[0, 2].set_title("(c) Corruption by patching", fontsize=8)
    h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=6.5, ncol=4, loc="lower center"); fig.tight_layout(rect=(0, 0.035, 1, 1)); fig.savefig(FIG / "fig_mechanism_multi.pdf"); plt.close(fig)
    fig2, ax2 = plt.subplots(1, len(MODELS), figsize=(7.0, 1.8), squeeze=False); ar = {}
    for mi, (key, pk, nz, name, nlayer, s_) in enumerate(MODELS):
        rows_ = pickle.load(open(RAW / pk, "rb")); h2_ = [r for r in rows_ if r["color"] == "yellow_high_contrast" and r["size"] == 2]; ar[key] = {}
        for c, lab, col in CONDS:
            A_ = np.stack([r[f"{c}/attn_dec"] for r in h2_]).astype(float); ax2[0, mi].plot(np.arange(1, A_.shape[1] + 1), A_.mean(0), color=col, lw=1.1, label=lab)
            ar[key][c] = float(A_[:, -8:].mean())
        ax2[0, mi].set_title(name, fontsize=8); ax2[0, mi].set_xlabel("Layer")
    ax2[0, 0].set_ylabel("Attention to decoy tokens"); h_, l_ = ax2[0, 0].get_legend_handles_labels(); fig2.legend(h_, l_, frameon=False, fontsize=6.5, ncol=4, loc="lower center"); fig2.tight_layout(rect=(0, 0.06, 1, 1)); fig2.savefig(FIG / "fig_mechanism_attention.pdf"); plt.close(fig2)
    for k in out: out[k]["attn_last8_mean"] = ar[k]
    fig3, ax3 = plt.subplots(1, 2, figsize=(4.6, 2.3)); mcols = {"qwen25vl_3b": BLUE, "qwen3vl_4b": ORANGE, "internvl3_8b": VIOLET}; names_ = {m[0]: m[3] for m in MODELS}
    style_axis(ax3[0]); style_axis(ax3[1])
    for key, *_ in MODELS:
        rr = out[key]["patching"].get("BOX")
        if rr: xs_ = np.linspace(0, 1, len(rr["restore"])); ax3[0].plot(xs_, rr["restore"], color=mcols[key], lw=1.6, label=names_[key])
    ax3[0].axhline(1, color=GRID, lw=0.7); ax3[0].axhline(0, color=GRID, lw=0.7); ax3[0].set_xlabel("Patched layer (relative depth)", fontsize=7); ax3[0].set_ylabel("Restoration of margin", fontsize=7); ax3[0].set_ylim(-0.2, 1.3); ax3[0].legend(frameon=False, fontsize=5.6, loc="lower left"); ax3[0].tick_params(labelsize=6.5)
    ax3[0].set_title("Marker evidence injected early,\noverwritten by late layers", fontsize=6.6, loc="left")
    wd = 0.26
    for ci, (c, lab, col) in enumerate([("CLEAN", "No marker", INK), ("BOX", "Box", RED), ("ARROW", "Arrow", BLUE)]):
        ax3[1].bar(np.arange(3) + (ci - 1) * wd, [out[k]["by_size"][2]["margin"][c][0] for k, *_ in MODELS], wd, color=col, label=lab, edgecolor="white", lw=0.4, zorder=3)
    ax3[1].set_xticks(range(3)); ax3[1].set_xticklabels(["Q2.5-3B", "Q3-4B", "IVL3-8B"], fontsize=6.5); ax3[1].axhline(0, color=INK, lw=0.6); ax3[1].set_ylabel("Final margin (nats)", fontsize=7); ax3[1].legend(frameon=False, fontsize=5.6); ax3[1].tick_params(labelsize=6.5)
    ax3[1].set_title("A box flips the margin negative\non tiny decoys", fontsize=6.6, loc="left")
    fig3.tight_layout(w_pad=2.2); fig3.savefig(FIG / "fig_mechanism_compact.pdf"); plt.close(fig3)
    (AGG / "mechanism_multi.json").write_text(json.dumps(out, indent=1, default=float))
    tex = [r"\begin{tabular}{llcccc}", r"\toprule", r"Model & Decoy & No marker & Box 6\,px & Box on edge & Arrow \\", r"\midrule"]
    for key, _, _, name, _, _ in MODELS:
        for sz in (2, 8):
            m = out[key]["by_size"][sz]["margin"]; tex.append(f"{name} & {2*sz}\\,px & " + " & ".join(f"{m[c][0]:+.1f}" for c, _, _ in CONDS) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]; (TAB / "table_mechanism_margins.tex").write_text("\n".join(tex) + "\n")
    print(json.dumps({k: {"by_size": {s: v["margin"]["BOX"][0] for s, v in d["by_size"].items()}, "shift": d["vision_token_relative_shift_4px"]} for k, d in out.items()}, default=float)[:700])

if __name__ == "__main__": main()
