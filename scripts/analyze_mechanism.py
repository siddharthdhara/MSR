"""Aggregate results/raw/mechanism (Qwen2.5-VL-3B activation analysis) -> JSON, tables, figures (Sec. 8)."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stats_util import wilson, mcnemar, pct_tex, fmt_p
ROOT = Path(__file__).resolve().parents[1]; RAW = ROOT / "results" / "raw" / "mechanism"; AGG = ROOT / "results" / "aggregated"; FIG = ROOT / "paper" / "figures"; TAB = ROOT / "results" / "tables"
BLUE, ORANGE, AQUA, VIOLET, INK, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#33332f", "#d9d8d2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
CONDS = [("CLEAN", "No marker", INK), ("BOX", "Box (6px gap)", ORANGE), ("THIN_BOX", "Thin box on edge", VIOLET), ("ARROW", "Arrow (no overlap)", BLUE)]
PATCH_LAYERS = list(range(0, 36, 2)) + [35]
rng = np.random.default_rng(0)

def boot(x, f=np.mean, B=2000):
    x = np.asarray(x); idx = rng.integers(0, len(x), (B, len(x))); v = f(x[idx], axis=1); return float(f(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def curve(rows, key):
    A = np.stack([r[key] for r in rows]); out = [boot(A[:, j]) for j in range(A.shape[1])]; return np.array(out)

def main(pkl="qwen25vl_3b_mech.pkl"):
    rows = pickle.load(open(RAW / pkl, "rb")); hc = [r for r in rows if r["color"] == "yellow_high_contrast"]; R = {"n_cases": len(rows), "n_high_contrast": len(hc)}
    # 1. final margins
    R["margin"] = {c: boot([r[f"{c}/margin"] for r in hc]) for c, _, _ in CONDS}
    R["acc_first_token_yellow"] = {c: float(np.mean([r[f"{c}/pred_yellow"] for r in hc])) for c, _, _ in CONDS}
    R["margin_paired_vs_clean"] = {}
    for c, _, _ in CONDS[1:]:
        dlt = np.array([r[f"{c}/margin"] - r["CLEAN/margin"] for r in hc]); R["margin_paired_vs_clean"][c] = {"mean_delta": boot(dlt), "frac_decrease": float((dlt < 0).mean()), "wilcoxon_p": float(__import__("scipy.stats").stats.wilcoxon(dlt).pvalue)}
    # 2-3. logit lens, attention
    hs2 = [r for r in hc if r["size"] == 2]   # curves shown for the 4-px decoys, where the behavioural effect lives
    lens = {c: curve(hs2, f"{c}/lens") for c, _, _ in CONDS}; attn = {c: curve(hs2, f"{c}/attn_dec") for c, _, _ in CONDS}; attn_img = {c: curve(hs2, f"{c}/attn_img") for c, _, _ in CONDS}
    # 4. patching (normalised): restoration of marked run by clean decoy-neighbourhood states; corruption of clean run by marked states
    P = {}
    for c in ("BOX", "THIN_BOX", "ARROW"):
        use = [r for r in hs2 if abs(r["CLEAN/margin"] - r[f"{c}/margin"]) > 1.0 and r["CLEAN/margin"] > r[f"{c}/margin"]]
        den = np.array([r["CLEAN/margin"] - r[f"{c}/margin"] for r in use])
        rest = np.stack([(r[f"{c}/patch_restore"] - r[f"{c}/margin"]) for r in use]) / den[:, None]
        corr = np.stack([(r["CLEAN/margin"] - r[f"{c}/patch_corrupt"]) for r in use]) / den[:, None]
        P[c] = {"n_used": len(use), "restore": np.array([boot(rest[:, j], np.median) for j in range(rest.shape[1])]), "corrupt": np.array([boot(corr[:, j], np.median) for j in range(corr.shape[1])])}
    R["patching"] = {c: {"n_used": P[c]["n_used"], "restore_median_by_layer": dict(zip(PATCH_LAYERS, P[c]["restore"][:, 0].round(3).tolist())), "corrupt_median_by_layer": dict(zip(PATCH_LAYERS, P[c]["corrupt"][:, 0].round(3).tolist()))} for c in P}
    # figure: 4 panels
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.2)); axs = axs.ravel(); x = np.arange(1, 37)
    for c, lab, col in CONDS:
        m = lens[c]; axs[0].plot(x, m[:, 0], color=col, lw=1.3, label=lab, zorder=3 if c != "CLEAN" else 2); axs[0].fill_between(x, m[:, 1], m[:, 2], color=col, alpha=0.12, lw=0)
        a = attn[c]; axs[1].plot(x, a[:, 0], color=col, lw=1.1); axs[1].fill_between(x, a[:, 1], a[:, 2], color=col, alpha=0.12, lw=0)
    axs[0].set_title("(a) Logit lens at last token", fontsize=8); axs[0].set_xlabel("Layer"); axs[0].set_ylabel("Decoy-vs-stale log-odds"); axs[0].axhline(0, color=GRID, lw=0.6)
    axs[1].set_title("(b) Attention to decoy tokens", fontsize=8); axs[1].set_xlabel("Layer"); axs[1].set_ylabel("last-token attention mass")
    xs = np.arange(len(PATCH_LAYERS))
    for c, lab, col in CONDS[1:]:
        for ax, k in ((axs[2], "restore"), (axs[3], "corrupt")):
            m = P[c][k]; ax.plot(xs, m[:, 0], color=col, lw=1.1, label=lab); ax.fill_between(xs, m[:, 1], m[:, 2], color=col, alpha=0.12, lw=0)
    axs[2].set_title("(c) Patch clean $\\to$ marked: restoration", fontsize=8); axs[3].set_title("(d) Patch marked $\\to$ clean: corruption", fontsize=8)
    for ax in axs[2:]: ax.set_xticks(xs[::3]); ax.set_xticklabels([PATCH_LAYERS[i] for i in range(0, len(PATCH_LAYERS), 3)]); ax.set_xlabel("Patched layer"); ax.set_ylim(-0.1, 1.15); ax.axhline(0, color=GRID, lw=0.6); ax.axhline(1, color=GRID, lw=0.6)
    axs[2].set_ylabel("Normalised effect (median)")
    h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=6.5, ncol=4, loc="lower center"); fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(FIG / "fig_mechanism_activation.pdf"); plt.close(fig)
    # 5. colour probe on vision-tower tokens
    fp = RAW / "vision_feats.npz"
    if fp.exists():
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GroupKFold
        F = np.load(fp); Fc, Fb, Fa = F["CLEAN"].astype(np.float32), F["BOX"].astype(np.float32), F["ARROW"].astype(np.float32); n = len(rows)
        X, y, g = [], [], []; sel = {}
        for i, r in enumerate(rows):
            lab = r["tok_label"]; dec = np.where(lab == lab.max())[0]; neg = rng.choice(np.where(lab == 0)[0], 6, replace=False); idx = np.concatenate([dec[:1], neg]); sel[i] = idx
        def feats(Fm): return np.concatenate([Fm[i][sel[i]] for i in range(n)]); 
        ys = np.concatenate([[1] + [0] * 6 for _ in range(n)]); gs = np.repeat(np.arange(n), 7)
        XC, XB, XA = feats(Fc), feats(Fb), feats(Fa); aucs = {"CLEAN": [], "BOX": [], "ARROW": []}
        for tr, te in GroupKFold(5).split(XC, ys, gs):
            clf = LogisticRegression(max_iter=2000, C=0.1).fit(XC[tr], ys[tr])
            for k, Xm in (("CLEAN", XC), ("BOX", XB), ("ARROW", XA)): aucs[k].append(roc_auc_score(ys[te], clf.decision_function(Xm[te])))
        R["vision_probe_auc_decoy_token"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in aucs.items()}
        d_box = [np.linalg.norm(Fb[i][rows[i]["tok_label"].argmax() if False else np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]] - Fc[i][np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]]) for i in range(n)]
        d_arr = [np.linalg.norm(Fa[i][np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]] - Fc[i][np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]]) for i in range(n)]
        nrm = [np.linalg.norm(Fc[i][np.where(rows[i]["tok_label"] == rows[i]["tok_label"].max())[0][0]]) for i in range(n)]
        R["vision_token_relative_shift"] = {"BOX": boot(np.array(d_box) / np.array(nrm)), "ARROW": boot(np.array(d_arr) / np.array(nrm))}
    # stratified margins by decoy size
    R["by_size"] = {}
    for sz in (2, 8):
        h = [r for r in hc if r["size"] == sz]
        R["by_size"][sz] = {"n": len(h), "margin": {c: boot([r[f"{c}/margin"] for r in h]) for c, _, _ in CONDS}, "pred_yellow": {c: float(np.mean([r[f"{c}/pred_yellow"] for r in h])) for c, _, _ in CONDS}}
    # information retained in the vision tower? probe: decoy token vs marker-only tokens (BOX), within-condition and transferred from CLEAN
    if fp.exists():
        from scripts.marker_study import cases, render, box
        marker_tokens = {}
        for c in cases():
            img = render(c["scene"], c["rgb"]); dec = c["scene"].objects[-1]; a_ = np.array(box(img, dec.bbox(), 6)); b_ = np.array(img)
            mk = (a_ == np.array([255, 0, 255])).all(-1) & ~(b_ == np.array([255, 0, 255])).all(-1); ys_, xs_ = np.nonzero(mk); s_ = 504 / 512
            marker_tokens[c["rid"]] = set((np.minimum(17, (ys_ * s_ // 28).astype(int)) * 18 + np.minimum(17, (xs_ * s_ // 28).astype(int))).tolist())
        idx_hc = [i for i, r in enumerate(rows) if r["color"] == "yellow_high_contrast"]; out = {}
        for sz in (2, 8):
            ii = [i for i in idx_hc if rows[i]["size"] == sz]; Xb, yb, gb, Xc, yc = [], [], [], [], []; Xct, yct = [], []
            for i in ii:
                r = rows[i]; dtok = int(np.where(r["tok_label"] == r["tok_label"].max())[0][0]); neg = [t for t in marker_tokens[r["case"]] if t != dtok]
                if len(neg) < 1: continue
                neg = list(rng.choice(neg, min(6, len(neg)), replace=False))
                for t, lab in [(dtok, 1)] + [(t, 0) for t in neg]: Xb.append(Fb[i][t]); yb.append(lab); gb.append(i); Xct.append(Fc[i][t]); yct.append(lab)
            Xb, yb, gb, Xct, yct = np.array(Xb), np.array(yb), np.array(gb), np.array(Xct), np.array(yct)
            aw = []; ac = []
            for tr, te in GroupKFold(5).split(Xb, yb, gb):
                clf = LogisticRegression(max_iter=2000, C=0.1).fit(Xb[tr], yb[tr]); aw.append(roc_auc_score(yb[te], clf.decision_function(Xb[te])))
                clf2 = LogisticRegression(max_iter=2000, C=0.1).fit(Xct[tr], yct[tr]); ac.append(roc_auc_score(yb[te], clf2.decision_function(Xb[te])))
            out[sz] = {"n_cases": len(set(gb.tolist())), "within_box_auc": [float(np.mean(aw)), float(np.std(aw))], "clean_probe_on_box_auc": [float(np.mean(ac)), float(np.std(ac))]}
        R["vision_probe_decoy_vs_marker_tokens"] = out
    (AGG / "mechanism.json").write_text(json.dumps(R, indent=1, default=float)); print(json.dumps({k: v for k, v in R.items() if k != "patching"}, indent=1, default=float)[:1500])

if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else "qwen25vl_3b_mech.pkl")
