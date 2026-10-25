"""Token-geometry account of the marker effect. Features (in vision-token cells, cell c = 28.4 px for Qwen2.5-VL at 512x512, 32 px for Qwen3-VL):
  x1 = log2(object_diameter / c)   (how many token cells the referent spans)
  x2 = log2((d_min + 1) / c)       (distance from the nearest marker pixel to the referent, in cells; d_min=inf for no marker -> x2 := 3)
Model: P(correct) = sigmoid(a_model + b1 x1 + b2 x2 + b3 x1 x2) on marker-present rows of ADS-Scale (+ NONE rows with x2=3), GEE clustered by scene.
Held-out check: 5-fold scene-grouped CV AUC. Transfer: the fitted law (fixed coefficients, per-dataset intercept re-estimated on NONE rows only) predicts
accuracy on real-image rows (V*Bench, TreeBench, COCO-SmallColor) from target size and marker geometry; reported as binned correlation."""
from __future__ import annotations
import json, sys, glob, os, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; AGG = ROOT / "results" / "aggregated"
CELL = {"qwen25vl_3b": 28.4, "qwen25vl_7b": 28.4, "qwen3vl_4b": 32.0, "qwen3vl_8b": 32.0, "internvl3_2b": 32.0, "internvl3_8b": 32.0, "llavaov_0.5b": 28.0, "llavaov_7b": 28.0, "smolvlm2_2b": 32.0}
MARK_CONDS = ["NONE", "THIN_BOX", "BOX6", "PAD16", "PAD32", "ARROW"]; FAR = 3.0

def feats(d, model):
    c = CELL[model]; x1 = np.log2(d.decoy_diam_px / c); dm = d.g_dmin.fillna(-1)
    x2 = np.where(d.condition == "NONE", FAR, np.log2((dm + 1) / c)); return np.c_[x1, x2, x1 * x2]

def main():
    R = {}; rows = []
    for f in sorted(glob.glob(str(ROOT / "results/raw/adsscale/*.jsonl"))):
        m = os.path.basename(f)[:-6]
        if m not in CELL: continue
        d = pd.read_json(f, lines=True).drop_duplicates("row_id"); d = d[d.condition.isin(MARK_CONDS)]
        if d.scene.nunique() < 600: continue
        X = feats(d, m); rows.append(pd.DataFrame({"model": m, "scene": d.scene.values, "y": (d.outcome == "CORRECT").astype(int).values, "x1": X[:, 0], "x2": X[:, 1], "x3": X[:, 2], "cond": d.condition.values, "diam": d.decoy_diam_px.values}))
    if not rows: print("no complete ADS-Scale models"); return
    A = pd.concat(rows); models = sorted(A.model.unique()); R["models"] = models
    M = pd.get_dummies(A.model).astype(float).values; Z = np.c_[A[["x1", "x2", "x3"]].values, M]
    aucs = []; aucs_base = []
    for tr, te in GroupKFold(5).split(Z, A.y, A.scene):
        clf = LogisticRegression(max_iter=3000, C=10.0, fit_intercept=False).fit(Z[tr], A.y.values[tr]); aucs.append(roc_auc_score(A.y.values[te], clf.decision_function(Z[te])))
        Zb = M; clf0 = LogisticRegression(max_iter=3000, C=10.0, fit_intercept=False).fit(Zb[tr], A.y.values[tr]); aucs_base.append(roc_auc_score(A.y.values[te], clf0.decision_function(Zb[te])))
    R["cv_auc_geometry"] = [float(np.mean(aucs)), float(np.std(aucs))]; R["cv_auc_model_only"] = [float(np.mean(aucs_base)), float(np.std(aucs_base))]
    clf = LogisticRegression(max_iter=3000, C=10.0, fit_intercept=False).fit(Z, A.y); R["coef"] = {"b1_log2diam_cells": float(clf.coef_[0][0]), "b2_log2dist_cells": float(clf.coef_[0][1]), "b3_interaction": float(clf.coef_[0][2])}
    # binned predicted vs observed on ADS-Scale (calibration)
    A["p"] = clf.predict_proba(Z)[:, 1]; A["bin"] = pd.qcut(A.p, 10, duplicates="drop"); cal = A.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")); R["calibration_ads"] = cal.reset_index(drop=True).to_dict("list")
    # transfer to real-image rows (Qwen models only: cell known); per-dataset/model intercept from NONE rows
    T = {}
    for ds in ("vstarbench", "treebench", "coco_smallcolor"):
        for m in ("qwen25vl_3b", "qwen25vl_7b", "qwen3vl_4b"):
            p = ROOT / f"results/raw/realworld/{ds}/{m}.jsonl"
            if not p.exists(): continue
            d = pd.read_json(p, lines=True).drop_duplicates("row_id"); d = d[d.condition.isin(["NONE", "BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW"])]
            L = d.image_long_side; gap = d.condition.map({"BOX_ON": 0}).fillna(0) + np.where(d.condition == "BOX_PAD", L * 6 / 512, 0) + np.where(d.condition == "BOX_TOKENGAP", L * 32 / 512, 0) + np.where(d.condition == "ARROW", L * 10 / 512, 0)
            c = CELL[m]; x1 = np.log2(d.target_min_side_px / c); x2 = np.where(d.condition == "NONE", FAR, np.log2((gap + 1) / c)); X = np.c_[x1, x2, x1 * x2]
            lin = X @ clf.coef_[0][:3]; d = d.assign(lin=lin, x1=x1)
            T[f"{ds}|{m}"] = {"n_rows": len(d)}
            # relative effect by size tertile: observed (marker-NONE) accuracy gap vs predicted logit gap
            d["tert"] = pd.qcut(d.x1, 3, labels=["small", "mid", "large"], duplicates="drop"); eff = []
            for t, g in d.groupby("tert", observed=True):
                for cnd in ["BOX_ON", "BOX_PAD", "BOX_TOKENGAP", "ARROW"]:
                    gn, gm = g[g.condition == "NONE"], g[g.condition == cnd]
                    if len(gn) and len(gm): eff.append({"tert": str(t), "cond": cnd, "obs_delta": float(gm.correct.mean() - gn.correct.mean()), "pred_delta_logit": float(gm.lin.mean() - gn.lin.mean()), "n": int(len(gm))})
            T[f"{ds}|{m}"]["effects"] = eff
            if len(eff) > 3: T[f"{ds}|{m}"]["spearman_obs_vs_pred"] = [float(x) for x in spearmanr([e["obs_delta"] for e in eff], [e["pred_delta_logit"] for e in eff])]
    R["transfer"] = T
    (AGG / "geometry_law.json").write_text(json.dumps(R, indent=1, default=float)); print(json.dumps({k: R[k] for k in ("models", "cv_auc_geometry", "cv_auc_model_only", "coef")}))
    print({k: v.get("spearman_obs_vs_pred") for k, v in T.items()})

if __name__ == "__main__": main()
