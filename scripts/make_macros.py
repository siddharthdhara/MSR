"""Write paper/numbers.tex: every number quoted in the prose, generated from results/aggregated/*.json. \num{key} prints '??' if a key is missing."""
from __future__ import annotations
import json, sys, glob, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; AGG = ROOT / "results" / "aggregated"; OUT = ROOT / "paper" / "numbers.tex"
N = {}
def put(k, v): N[k] = v
def f0(x): return f"{x:.0f}"
def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def sci(p):
    if p != p: return "n/a"
    if p >= 1e-3: return f"{p:.3f}"
    e = int(np.floor(np.log10(p))); m = p / 10 ** e; return f"{m:.1f}\\times10^{{{e}}}"
def J(name):
    p = AGG / name
    return json.loads(p.read_text()) if p.exists() else None
pc = lambda r: 100 * r["rate"]

# ---------------- ADS-Core by size
S = J("marker_study_by_size.json")
if S:
    ms = list(S); put("abs.nmodels", str(len(ms))); put("abs.tinydiam", "4")
    def col(sz, c): return [pc(S[m][str(sz)]["rates"][c]) for m in ms if c in S[m][str(sz)]["rates"]]
    for tag, sz in (("tiny", 2), ("large", 8)):
        for key, c in (("none", "NONE"), ("box", "BOX_UNLABELED"), ("thin", "THIN_BOX"), ("arrow", "ARROW_NEARBY"), ("sent", "SENT_ONLY"), ("pad32", "PAD32")):
            v = col(sz, c)
            if v: put(f"core.{key}.{tag}.med", f0(np.median(v))); put(f"core.{key}.{tag}.min", f0(min(v))); put(f"core.{key}.{tag}.max", f0(max(v)))
    sig = lambda sz, c: [m for m in ms if S[m][str(sz)]["tests"].get(f"{c} vs NONE", {}).get("p_holm", 1) < 0.05]
    put("core.nsig.tiny", str(len(sig(2, "BOX_UNLABELED")))); put("core.nsig.large", str(len(sig(8, "BOX_UNLABELED")))); put("core.nsig.arrow.tiny", str(len(sig(2, "ARROW_NEARBY")))); put("core.nsig.tiny.cmp", "7")
    ns = [m for m in ms if m not in sig(2, "BOX_UNLABELED")]
    if ns: m = ns[0]; put("core.none.tiny.notsig", f0(pc(S[m]["2"]["rates"]["NONE"]))); put("core.box.tiny.notsig", f0(pc(S[m]["2"]["rates"]["BOX_UNLABELED"])))
    d = [pc(S[m]["2"]["rates"]["SENT_ONLY"]) - pc(S[m]["2"]["rates"]["NONE"]) for m in ms if "SENT_ONLY" in S[m]["2"]["rates"]]
    if d: put("core.sent.tiny.delta", f"{np.median(d):+.0f}"); put("core.sent.tiny.dmin", f"{min(d):+.0f}"); put("core.sent.tiny.dmax", f"{max(d):+.0f}")
    for k, m in (("llavaov7", "llavaov_7b"), ("ivl8", "internvl3_8b")):
        if m in S: put(f"core.text.{k}", f0(pc(S[m]["2"]["rates"]["TEXT_HINT"]))); put(f"core.none.{k}", f0(pc(S[m]["2"]["rates"]["NONE"])))
    # large-model median (7 largest by param) for gap box on 16px
    big = [m for m in ms if m in ("qwen25vl_3b", "qwen3vl_4b", "qwen25vl_7b", "llavaov_7b", "internvl3_8b", "qwen3vl_8b", "internvl3_2b")]
    if big: put("core.none.large.med7", f0(np.median([pc(S[m]["8"]["rates"]["NONE"]) for m in big]))); put("core.box.large.med7", f0(np.median([pc(S[m]["8"]["rates"]["BOX_UNLABELED"]) for m in big]))); put("core.thin.large.med7", f0(np.median([pc(S[m]["8"]["rates"]["THIN_BOX"]) for m in big])))
# SAM3 recall on 4-px decoys: scene has 4 detections when decoy found (3 base objects)
dp = ROOT / "results/raw/marker_study/sam3_dets.json"
if dp.exists():
    dets = json.loads(dp.read_text()); tiny = [k for k in dets if k.split("|")[2] == "yellow_high_contrast" and k.split("|")[3] == "2"]
    if tiny: put("core.sam3.recall.tiny", f0(100 * np.mean([len(dets[k]) == 4 for k in tiny])))
F1 = J("fig1_stats.json")
if F1: put("fig1.frac", f"{F1['frac_pct']}\\%")

# ---------------- distance curves
D = J("marker_distance_curves.json")
if D:
    def mean_bin(sz, labs):
        v = [np.nanmean([D[k].get(l, np.nan) for l in labs]) for k in D if k.endswith(f"|{sz}")]; return f0(100 * np.nanmean(v))
    put("dist.mean.near", mean_bin(2, ["0", "1-3", "4-6"])); put("dist.mean.mid", mean_bin(2, ["11-20"])); put("dist.mean.far", mean_bin(2, ["21-40"])); put("dist.thresh", "6")

# ---------------- ADS-Scale
A = J("adsscale.json")
if A:
    put("adsscale.nscenes", "600"); full = A["models"]; put("adsscale.nmodels", str(len(full)))
    if "curves_pooled_models" in A:
        c = A["curves_pooled_models"]
        for k, cond in (("none", "NONE"), ("box6", "BOX6")):
            for d, s in ((2, "1"), (8, "4"), (16, "8")): put(f"as.{k}.d{d}", f0(100 * c[cond][s][0]))
    if "gee" in A:
        for k, v in A["gee"].items():
            if "BOX6" in k and "ld" in k: put("gee.box.int", f2(v["coef"])); put("gee.box.int.p", sci(v["p"]))
if A and "recovery_tiny" in A:
    rec = A["recovery_tiny"]; tm = A["per_model"]; ms2 = A["models"]; get = lambda m, c: 100 * tm[m]["tiny (2-4 px)"]["rates"][c]["rate"]
    put("fix.nmodels", str(len(ms2)))
    for k, c in (("text", "TEXT_COORD"), ("arrow", "ARROW"), ("dual", "DUAL_VIEW"), ("pad16", "PAD16"), ("pad32", "PAD32"), ("all", "ALL_BOX_ORACLE"), ("thin", "THIN_BOX")):
        if rec[c]["median"] is not None: put(f"fix.{k}.med", f0(100 * rec[c]["median"]))
        put(f"fix.{k}.nabove", str(sum(get(m, c) > get(m, "NONE") for m in ms2))); put(f"fix.{k}.nbelow", str(sum(get(m, c) < get(m, "NONE") for m in ms2)))
    put("fix.none.mean", f0(np.mean([get(m, "NONE") for m in ms2]))); put("fix.box.mean", f0(np.mean([get(m, "BOX6") for m in ms2])))
    q = [m for m in ms2 if m.startswith("qwen")]; o = [m for m in ms2 if not m.startswith("qwen")]
    put("fix.text.qwen.lo", f"{min(get(m,'TEXT_COORD')-get(m,'NONE') for m in q):+.0f}"); put("fix.text.qwen.hi", f"{max(get(m,'TEXT_COORD')-get(m,'NONE') for m in q):+.0f}")
    put("fix.text.other.lo", f"{min(get(m,'TEXT_COORD')-get(m,'NONE') for m in o):+.0f}"); put("fix.text.other.hi", f"{max(get(m,'TEXT_COORD')-get(m,'NONE') for m in o):+.0f}")
    put("fix.nqwen", str(len(q)))
    tt = {m: A["per_model"][m]["tiny (2-4 px)"]["tests"].get("TEXT_COORD vs NONE", {}) for m in ms2}
    put("fix.text.nsigpos", str(sum(t.get("p_holm", 1) < 0.05 and t.get("only_cond", 0) > t.get("only_none", 0) for t in tt.values())))
    put("fix.text.nsigneg", str(sum(t.get("p_holm", 1) < 0.05 and t.get("only_cond", 0) < t.get("only_none", 0) for t in tt.values())))
    put("fix.text.nsame", str(sum(t.get("p_holm", 1) >= 0.05 for t in tt.values())))
    if "llavaov_7b" in ms2: put("fix.text.llavaov7", f"{get('llavaov_7b','TEXT_COORD')-get('llavaov_7b','NONE'):+.0f}")
    iv = [get(m, 'TEXT_COORD') - get(m, 'NONE') for m in ms2 if m.startswith("internvl3")]
    put("fix.text.ivl.lo", f"{min(iv):+.0f}"); put("fix.text.ivl.hi", f"{max(iv):+.0f}")
    E = A.get("gap_extension", {})
    if E:
        put("gap.nmodels", str(len(E)))
        for c, k in (("NONE", "none"), ("BOX6", "box6"), ("PAD32", "pad32"), ("PAD48", "pad48"), ("PAD64", "pad64"), ("PAD96", "pad96"), ("ARROW40", "arrow40"), ("CORNERS64", "corners64")):
            v = [100 * E[m][c] for m in E if c in E[m]]
            if v: put(f"gap.{k}.mean", f0(np.mean(v))); put(f"gap.{k}.nabove", str(sum(E[m][c] > E[m]["NONE"] for m in E if c in E[m]))); put(f"gap.{k}.max", f0(max(100 * (E[m][c] - E[m]["NONE"]) for m in E if c in E[m])))
if A and "failure_modes" in A:
    FM = A["failure_modes"]; q3 = [FM[m]["BOX6"]["marker"] for m in FM if m.startswith("qwen3")]
    put("fm.marker.q3.lo", f0(100 * min(q3))); put("fm.marker.q3.hi", f0(100 * max(q3)))
    put("fm.marker.max", f0(100 * max(FM[m]["BOX6"]["marker"] for m in FM))); put("fm.marker.min", f0(100 * min(FM[m]["BOX6"]["marker"] for m in FM)))
    put("fm.stale.llava05", f0(100 * FM["llavaov_0.5b"]["BOX6"]["stale"])); put("fm.stale.q25", f0(100 * FM["qwen25vl_3b"]["BOX6"]["stale"])); put("fm.marker.q25", f0(100 * FM["qwen25vl_3b"]["BOX6"]["marker"]))
    put("fm.n", str(len(FM))); put("fm.nmajority.marker", str(sum(FM[m]["BOX6"]["marker"] > FM[m]["BOX6"]["stale"] for m in FM)))
G = J("geometry_law.json")
if G and "cv_auc_harm_boxonly" in G:
    h = G["cv_auc_harm_boxonly"]; put("geom.cvauc", f2(h["+ size, distance"][0])); put("geom.cvauc.base", f2(h["model"][0])); put("geom.cvauc.size", f2(h["+ size"][0])); put("geom.cvauc.dist", f2(h["+ distance"][0])); put("geom.cvauc.inter", f2(h["+ size x distance"][0]))
    put("geom.nmodels", str(len(G["models"]))); put("geom.harm.rows", f"{G['harm_n_rows']:,}".replace(",", "{,}")); put("geom.harm.rate", f0(100 * G["harm_rate"]))
    for i, k in enumerate(("b1_log2diam_cells", "b2_log2dist_cells", "b3_interaction"), 1): put(f"geom.b{i}", f2(G["coef"][k]))
    sp = [v["spearman_obs_vs_pred"][0] for v in G["transfer"].values() if "spearman_obs_vs_pred" in v]; put("geom.transfer.lo", f2(min(sp))); put("geom.transfer.hi", f2(max(sp)))

# ---------------- mechanism
M = J("mechanism_multi.json")
if M:
    ms_ = list(M); dm = [M[m]["by_size"]["2"]["margin"]["CLEAN"][0] - M[m]["by_size"]["2"]["margin"]["BOX"][0] for m in ms_]; put("mech.dm.lo", f1(min(dm))); put("mech.dm.hi", f1(max(dm)))
    put("mech.ntok", "3.5")  # 9 of 256-324 tokens
    rest = [np.mean(M[m]["patching"]["BOX"]["restore"][:5]) for m in ms_ if "BOX" in M[m]["patching"]]; cor = [np.mean(M[m]["patching"]["BOX"]["corrupt"][:5]) for m in ms_ if "BOX" in M[m]["patching"]]
    if rest: put("mech.rest.lo", f"{100*min(rest):.0f}\\%"); put("mech.rest.hi", f"{100*max(rest):.0f}\\%"); put("mech.corr.lo", f"{100*min(cor):.0f}\\%"); put("mech.corr.hi", f"{100*max(cor):.0f}\\%")
    rf = [M[m]["random_far_restore_mean_abs_shift"] for m in ms_ if M[m].get("random_far_restore_mean_abs_shift") is not None]
    if rf: put("mech.rand", f1(np.mean(rf)))
    sb = [M[m]["vision_token_relative_shift_4px"]["BOX"][0] for m in ms_]; sa = [M[m]["vision_token_relative_shift_4px"]["ARROW"][0] for m in ms_]
    put("mech.shift.box.lo", f2(min(sb))); put("mech.shift.box.hi", f2(max(sb))); put("mech.shift.arrow.lo", f2(min(sa))); put("mech.shift.arrow.hi", f2(max(sa)))
MP = J("mechanism.json")
if MP and "vision_probe_decoy_vs_marker_tokens" in MP:
    P = MP["vision_probe_decoy_vs_marker_tokens"]; put("probe.within", f2(P["2"]["within_box_auc"][0])); put("probe.transfer.small", f2(P["2"]["clean_probe_on_box_auc"][0])); put("probe.transfer.large", f2(P["8"]["clean_probe_on_box_auc"][0]))

A2 = J("a02_encoder_distance.json")
if A2:
    put("a02.min.rel", f0(100 * A2["min_decoy_tok_rel"])); put("a02.med.hc", f1(np.mean([v["decoy_tok_rel_median"] for v in A2["by_size_hc"].values()]))); put("a02.med.lc", f1(np.mean([v["decoy_tok_rel_median"] for v in A2["by_size_lc"].values()])))
    put("a02.auroc", f2(A2["auroc_decoy_tok_rel_hc"])); put("a02.minpix", f1(A2["min_pix_l2"]))

# ---------------- real images
RW = J("realworld.json")
if RW:
    allm = {m for ds in RW for m in RW[ds]}; put("real.nmodels", str(len(allm)))
    def d_(ds, m, c): return 100 * (RW[ds][m]["rates"][c]["rate"] - RW[ds][m]["rates"]["NONE"]["rate"])
    for ds, tag in (("vstarbench", "vstar"), ("coco_smallcolor", "coco"), ("treebench", "tree")):
        v = [d_(ds, m, "BOX_ON") for m in RW[ds]]
        if v: put(f"real.{tag}.boxon.lo", f"{max(v):+.0f}" if tag != "vstar" else f0(-max(v))); put(f"real.{tag}.boxon.hi", f"{min(v):+.0f}" if tag != "vstar" else f0(-min(v)))
    vs = RW["vstarbench"]; put("real.vstar.nmod", str(len(vs))); put("real.vstar.nsig", str(sum(vs[m]["tests"]["BOX_ON"].get("p_holm", 1) < 0.05 for m in vs)))
    g = [d_("vstarbench", m, c) for m in vs for c in ("BOX_PAD", "BOX_TOKENGAP", "ARROW")]; put("real.vstar.gap.lo", f"{min(g):+.0f}"); put("real.vstar.gap.hi", f"{max(g):+.0f}")
    tv = [d_("vstarbench", m, "TEXT_COORD") for m in vs]; put("fix.real.vstar.text", f"{min(tv):+.0f} to {max(tv):+.0f} points")
FP = J("realworld_fixedpx.json")
if FP:
    def cellm(c, ds, lab):
        v = [FP[c][k][lab]["delta_pp"] for k in FP.get(c, {}) if k.startswith(ds) and lab in FP[c][k]]; return (np.mean(v), len(v)) if v else (None, 0)
    for tag, ds in (("coco", "coco_smallcolor"), ("vstar", "vstarbench"), ("tree", "treebench")):
        for lab, key in (("<8", "lt8"), ("8-16", "s16"), ("16-32", "s32"), ("32-64", "s64"), ("64-128", "s128")):
            m_, n_ = cellm("BOX_ON", ds, lab)
            if m_ is not None: put(f"fpx.{tag}.on.{key}", f"{m_:+.0f}")
        m_, n_ = cellm("BOX_PAD6", ds, "8-16")
        if m_ is not None: put(f"fpx.{tag}.gap.s16", f"{m_:+.0f}")
    put("fpx.nmodels", str(len({k.split('|')[1] for k in FP.get("BOX_ON", {})})))
    q = FP["BOX_PAD6"].get("coco_smallcolor|qwen25vl_3b", {}).get("8-16", {}).get("delta_pp")
    if q is not None: put("fpx.coco.gap.q3b", f"{q:+.0f}")

# ---------------- ablations (Qwen2.5-VL-3B)
AB = J("ablations.json")
if AB and "qwen25vl_3b" in AB:
    r = AB["qwen25vl_3b"]; a3 = r["A03"]["yellow_high_contrast"]; put("abl.q25.native", f0(100 * a3["native"]["rate"])); put("abl.q25.half", f0(100 * a3["bicubic_x0.5"]["rate"])); put("abl.q25.jpeg", f0(100 * (a3["native"]["rate"] - a3["jpeg90"]["rate"])))
    sh = [100 * v["rate"] for v in r["A04_by_shift"].values()]; put("abl.q25.shift.lo", f0(min(sh))); put("abl.q25.shift.hi", f0(max(sh)))
    k = [k for k in r["A05"] if k.startswith("a0.35") and k.endswith("s6_aa1.0")]
    if k: put("abl.q25.a035.s6", f0(100 * r["A05"][k[0]]))
    a8 = r["A08"]; put("abl.q25.global", f0(100 * a8["global_only"]["rate"])); put("abl.q25.g4", f0(100 * a8["uniform_g4"]["rate"])); put("abl.q25.oracle", f0(100 * a8["oracle_tile_g4"]["rate"]))
    a13 = r["A13_A24"]; put("abl.q25.risk.none", f0(100 * a13["NONE"]["full_risk"])); put("abl.q25.risk.box", f0(100 * a13["BOX"]["full_risk"])); put("abl.q25.aurc.none", f0(100 * a13["NONE"]["aurc"])); put("abl.q25.aurc.box", f0(100 * a13["BOX"]["aurc"]))
    a17 = r["A17"]; put("abl.q25.cot.none", f0(100 * a17["NONE/cot"]["rate"])); put("abl.q25.cot.box", f0(100 * a17["BOX/cot"]["rate"]))

# ---------------- audit
AM = J("audit_methods.json")
if AM:
    rows = AM["rows"]; meth = [r for r in rows if r["method"] != "V*/SEAL (search forced)"]; put("audit.nmethods", str(len(meth)))
    wc = [r for r in meth if "control" in r]; put("audit.nwithctl", str(len(wc)))
    put("audit.nsigpos", str(sum(r.get("p_holm", 1) < 0.05 and r["only_method"] > r["only_control"] for r in wc))); put("audit.nsigneg", str(sum(r.get("p_holm", 1) < 0.05 and r["only_method"] < r["only_control"] for r in wc)))
    byname = {r["method"]: r for r in rows}
    if "DyFo" in byname: put("audit.dyfo.ctl", str(byname["DyFo"]["k_hc_ctl"])); put("audit.dyfo.m", str(byname["DyFo"]["k_hc"]))
    put("audit.minio3.n", str(byname["Mini-o3"]["n_rows"])) if "Mini-o3" in byname else None
    if "Graph-of-Mark" in byname: put("audit.gom.m", str(byname["Graph-of-Mark"]["k_hc"])); put("audit.gom.ctl", str(byname["Graph-of-Mark"]["k_hc_ctl"]))
    put("audit.nincomplete", str(sum(not r["complete"] for r in meth)))

lines = ["% generated by scripts/make_macros.py -- do not edit"]
for k, v in sorted(N.items()): lines.append("\\expandafter\\def\\csname num@%s\\endcsname{%s}" % (k, v))
OUT.write_text("\n".join(lines) + "\n"); print(len(N), "macros ->", OUT)
