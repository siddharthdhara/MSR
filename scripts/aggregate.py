"""Aggregate all results/raw/*.json(l) into results/aggregated/summary.json
and results/tables/*.tex (auto-generated LaTeX table rows), so every number
in the paper has a machine-readable provenance trail (CLAUDE.md sec.3:
"every LaTeX table cell must have a provenance lookup"). Idempotent: rerun
any time results change; never hand-edit the generated .tex table files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import scipy.stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "results" / "raw"
AGG = ROOT / "results" / "aggregated"
TABLES = ROOT / "results" / "tables"
AGG.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int):
    if n == 0:
        return (float("nan"), float("nan"))
    lo, hi = st.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return (lo, hi)


def mcnemar_p(only_a: int, only_b: int) -> float:
    if only_a + only_b == 0:
        return float("nan")
    return st.binomtest(only_a, only_a + only_b, p=0.5).pvalue


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def pct(k, n):
    return f"{k}/{n}={k/n:.1%}" if n else "n/a"


def tex_escape_label(s: str) -> str:
    """LaTeX-safe rendering of a snake_case condition/style label: underscores
    are subscript operators outside math mode and must be escaped, or every
    row whose label contains '_' silently breaks table compilation."""
    return s.replace("_", r"\_")


def pct_tex(x: float) -> str:
    """LaTeX-safe percent formatting: '%' is a comment character in LaTeX
    and must be escaped, or every table row would silently truncate at the
    first percent sign when compiled."""
    return f"{x*100:.1f}\\%"


def fmt_ci(lo, hi):
    return f"[{pct_tex(lo)},{pct_tex(hi)}]" if lo == lo else "[n/a]"


def fmt_p(p):
    if p != p:
        return "n/a"
    if p < 0.0001:
        return f"{p:.1e}"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# Table: Main baseline comparison on the 80-case CHANGED_UNIQUE benchmark
# (direct prompt, ambiguity prompt, enumerate+recompute, Florence-2, SAM3)
# ---------------------------------------------------------------------------
def table_main_baselines():
    rows = []

    qwen = load_jsonl(RAW / "batch_ambiguity_sweep.jsonl")
    qwen = qwen[qwen.status == "OK"]
    # NOTE: correctness is model_correct_per_postedit_graph (answered "yellow"), which is
    # DISTINCT from "not stale" (model_gave_stale_preedit_answer == False) -- a non-stale answer
    # can still be a wrong/hallucinated answer that is neither the correct nor the stale color.
    # Using the correct field directly, not its complement of staleness.
    k = qwen.model_correct_per_postedit_graph.sum()
    n = len(qwen)
    lo, hi = wilson_ci(k, n)
    rows.append(("Direct prompt (Qwen2.5-VL-3B)", n, k, lo, hi))

    amb = json.loads((RAW / "ambiguity_prompt_baseline.json").read_text())
    k_amb = sum(1 for r in amb["rows"] if r["correct_per_postedit_graph"])
    n_amb = len(amb["rows"])
    lo_a, hi_a = wilson_ci(k_amb, n_amb)
    rows.append((r"Ambiguity-prompt baseline (illustrative only, $n=2$)", n_amb, k_amb, lo_a, hi_a))

    enum = load_jsonl(RAW / "enumerate_recompute_baseline.jsonl")
    enum = enum[enum.status == "OK"]
    k_e = (enum.baseline_outcome == "CORRECT").sum()
    n_e = len(enum)
    lo_e, hi_e = wilson_ci(k_e, n_e)
    rows.append(("VLM-enumerate + symbolic recompute", n_e, k_e, lo_e, hi_e))

    flo = load_jsonl(RAW / "florence2_detect_recompute_baseline.jsonl")
    flo = flo[flo.status == "OK"]
    k_f = (flo.baseline_outcome == "CORRECT").sum()
    n_f = len(flo)
    lo_f, hi_f = wilson_ci(k_f, n_f)
    rows.append(("Florence-2 detect + symbolic recompute", n_f, k_f, lo_f, hi_f))

    sam = load_jsonl(RAW / "sam3_detect_recompute_baseline.jsonl")
    sam = sam[sam.status == "OK"]
    k_s = (sam.baseline_outcome == "CORRECT").sum()
    n_s = len(sam)
    lo_s, hi_s = wilson_ci(k_s, n_s)
    rows.append(("SAM3 detect + symbolic recompute", n_s, k_s, lo_s, hi_s))

    out = {"rows": [
        {"method": m, "n": n, "k": int(k), "correct_rate": k / n if n else None,
         "ci_lo": lo, "ci_hi": hi}
        for m, n, k, lo, hi in rows
    ]}
    (AGG / "table_main_baselines.json").write_text(json.dumps(out, indent=2))

    tex = []
    tex.append(r"\begin{tabular}{p{4.4cm}ccc}")
    tex.append(r"\toprule")
    tex.append(r"Method & $n$ & Correct rate & 95\% CI \\")
    tex.append(r"\midrule")
    for m, n, k, lo, hi in rows:
        tex.append(f"{m} & {n} & {pct_tex(k/n)} & {fmt_ci(lo,hi)} \\\\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    (TABLES / "table_main_baselines.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: Cross-model grounding ablation (final, n=157 each) with McNemar stats
# ---------------------------------------------------------------------------
def analyze_grounding(path: Path):
    df = load_jsonl(path)
    df = df[df.status == "OK"]
    sub = df[df.sam3_found_decoy]
    hc = sub[sub.color == "yellow_high_contrast"]
    lc = sub[sub.color == "near_background_low_contrast"]

    def block(d):
        k_u = (d.outcome_ungrounded == "CORRECT").sum()
        k_g = (d.outcome_grounded == "CORRECT").sum()
        n = len(d)
        only_g = ((d.outcome_ungrounded != "CORRECT") & (d.outcome_grounded == "CORRECT")).sum()
        only_u = ((d.outcome_ungrounded == "CORRECT") & (d.outcome_grounded != "CORRECT")).sum()
        p = mcnemar_p(only_g, only_u)
        return {
            "n": n, "k_ungrounded": int(k_u), "k_grounded": int(k_g),
            "ungrounded_rate": k_u / n if n else None, "grounded_rate": k_g / n if n else None,
            "ungrounded_ci": wilson_ci(k_u, n), "grounded_ci": wilson_ci(k_g, n),
            "only_grounded_correct": int(only_g), "only_ungrounded_correct": int(only_u),
            "mcnemar_p": p,
        }

    return {"overall": block(sub), "high_contrast": block(hc), "low_contrast": block(lc)}


def table_grounding_crossmodel():
    qwen = analyze_grounding(RAW / "grounding_ablation.jsonl")
    llava = analyze_grounding(RAW / "grounding_ablation_llava_ov.jsonl")
    out = {"Qwen2.5-VL-3B-Instruct": qwen, "LLaVA-OneVision-0.5B": llava}
    (AGG / "table_grounding_crossmodel.json").write_text(json.dumps(out, indent=2, default=str))

    tex = []
    tex.append(r"\begin{tabular}{llcccc}")
    tex.append(r"\toprule")
    tex.append(r"Model & Condition & $n$ & Ungrounded & Grounded & McNemar $p$ \\")
    tex.append(r"\midrule")
    for model_name, res in out.items():
        for cond_label, key in [("Overall", "overall"), ("High-contrast", "high_contrast"),
                                 ("Low-contrast", "low_contrast")]:
            b = res[key]
            u_lo, u_hi = b["ungrounded_ci"]
            g_lo, g_hi = b["grounded_ci"]
            # Note: low-contrast cases sit at a 0%/0% floor with zero discordant pairs in both
            # models, so ALL of "overall"'s discordant pairs come from high-contrast -- the
            # overall and high-contrast McNemar p-values are therefore numerically identical by
            # construction, not a bug. Flagged explicitly rather than silently duplicated.
            p_str = fmt_p(b["mcnemar_p"])
            if key == "overall":
                p_str += r"$^{\dagger}$"
            tex.append(
                f"{model_name} & {cond_label} & {b['n']} & "
                f"{pct_tex(b['ungrounded_rate'])} {fmt_ci(u_lo,u_hi)} & "
                f"{pct_tex(b['grounded_rate'])} {fmt_ci(g_lo,g_hi)} & "
                f"{p_str} \\\\"
            )
    tex.append(r"\bottomrule")
    tex.append(r"\multicolumn{6}{p{0.9\linewidth}}{\footnotesize $^{\dagger}$Identical to the "
               r"High-contrast row: low-contrast cases sit at a 0\% floor in both conditions with "
               r"zero discordant pairs, so all discordant pairs (and hence the McNemar test) come "
               r"entirely from the high-contrast subset.}")
    tex.append(r"\end{tabular}")
    (TABLES / "table_grounding_crossmodel.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: Mark-density mechanism ablation (NONE/DECOY_ONLY/OTHERS_ONLY/ALL)
# ---------------------------------------------------------------------------
def table_mark_density():
    df = load_jsonl(RAW / "mark_density_ablation.jsonl")
    hc = df[df.color == "yellow_high_contrast"]
    hc = hc.copy()
    hc["base_id"] = hc.row_id.str.rsplit("|", n=1).str[0]
    pivot = hc.pivot(index="base_id", columns="condition", values="outcome")

    rows = []
    for cond in ["NONE", "DECOY_ONLY", "OTHERS_ONLY", "ALL"]:
        sub = hc[hc.condition == cond]
        k = (sub.outcome == "CORRECT").sum()
        n = len(sub)
        lo, hi = wilson_ci(k, n)
        if cond != "NONE":
            only_c = ((pivot["NONE"] != "CORRECT") & (pivot[cond] == "CORRECT")).sum()
            only_none = ((pivot["NONE"] == "CORRECT") & (pivot[cond] != "CORRECT")).sum()
            p = mcnemar_p(only_c, only_none)
        else:
            p = float("nan")
        rows.append({"condition": cond, "n": n, "k": int(k), "rate": k / n if n else None,
                     "ci": (lo, hi), "mcnemar_p_vs_none": p})

    out = {"rows": rows}
    (AGG / "table_mark_density.json").write_text(json.dumps(out, indent=2, default=str))

    tex = [r"\begin{tabular}{lccc}", r"\toprule",
           r"Condition & $n$ & Correct rate & McNemar $p$ vs.\ NONE \\", r"\midrule"]
    for r in rows:
        lo, hi = r["ci"]
        tex.append(f"{tex_escape_label(r['condition'])} & {r['n']} & {pct_tex(r['rate'])} {fmt_ci(lo,hi)} & {fmt_p(r['mcnemar_p_vs_none'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_mark_density.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: Mark-style mechanism ablation (overlap vs proximity)
# ---------------------------------------------------------------------------
def table_mark_style():
    df = load_jsonl(RAW / "mark_style_ablation.jsonl")
    hc = df[df.color == "yellow_high_contrast"]
    hc = hc.copy()
    hc["base_id"] = hc.row_id.str.rsplit("|", n=1).str[0]
    pivot = hc.pivot(index="base_id", columns="style", values="outcome")

    rows = []
    for style in ["NONE", "BOX_LABELED", "BOX_UNLABELED", "THIN_BOX", "ARROW_NEARBY"]:
        sub = hc[hc.style == style]
        k = (sub.outcome == "CORRECT").sum()
        n = len(sub)
        lo, hi = wilson_ci(k, n)
        if style != "NONE":
            only_s = ((pivot["NONE"] != "CORRECT") & (pivot[style] == "CORRECT")).sum()
            only_none = ((pivot["NONE"] == "CORRECT") & (pivot[style] != "CORRECT")).sum()
            p = mcnemar_p(only_s, only_none)
        else:
            p = float("nan")
        rows.append({"style": style, "n": n, "k": int(k), "rate": k / n if n else None,
                     "ci": (lo, hi), "mcnemar_p_vs_none": p})

    out = {"rows": rows}
    (AGG / "table_mark_style.json").write_text(json.dumps(out, indent=2, default=str))

    tex = [r"\begin{tabular}{lccc}", r"\toprule",
           r"Marker style & $n$ & Correct rate & McNemar $p$ vs.\ NONE \\", r"\midrule"]
    for r in rows:
        lo, hi = r["ci"]
        tex.append(f"{tex_escape_label(r['style'])} & {r['n']} & {pct_tex(r['rate'])} {fmt_ci(lo,hi)} & {fmt_p(r['mcnemar_p_vs_none'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_mark_style.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: SAM3 boundary search summary (collision/detection floor)
# ---------------------------------------------------------------------------
def table_sam3_boundary():
    data = json.loads((RAW / "sam3_adversarial_search.json").read_text())
    rows = data["rows"]
    real_rows = [r for r in rows if r["contrast_t"] > 0.0]
    n = len(real_rows)
    k = sum(1 for r in real_rows if r["detected"])
    lo, hi = wilson_ci(k, n)
    out = {"n": n, "k_detected": k, "rate": k / n, "ci": [lo, hi], "raw_rows": rows}
    (AGG / "table_sam3_boundary.json").write_text(json.dumps(out, indent=2))

    sizes = sorted(set(r["decoy_size_px"] for r in rows))
    contrasts = sorted(set(r["contrast_t"] for r in rows))
    grid = {s: {c: None for c in contrasts} for s in sizes}
    for r in rows:
        grid[r["decoy_size_px"]][r["contrast_t"]] = r

    tex = [r"\begin{tabular}{r" + "c" * len(contrasts) + "}", r"\toprule",
           "Size (px) & " + " & ".join(f"$t={c}$" for c in contrasts) + r" \\", r"\midrule"]
    for s in sizes:
        cells = []
        for c in contrasts:
            r = grid[s][c]
            if r is None:
                cells.append("--")
            elif c == 0.0:
                cells.append(r"\textit{n/a}")  # degenerate background-identical cell
            else:
                mark = r"\checkmark" if r["detected"] else r"$\times$"
                cells.append(f"{mark} ({r['score']:.2f})")
        tex.append(f"{s} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_sam3_boundary.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: base layout specifications (for the benchmark-construction section)
# ---------------------------------------------------------------------------
def table_layouts():
    from ads.scene_graph.layouts import LAYOUTS

    tex = [r"\begin{tabular}{lccc}", r"\toprule",
           r"Layout & Circle (R) & Square (B) & Triangle (G) \\", r"\midrule"]
    for name, spec in LAYOUTS.items():
        by_shape = {shape: (cx, cy) for shape, _, cx, cy, _ in spec}
        tex.append(
            f"{tex_escape_label(name)} & {by_shape['circle']} & {by_shape['square']} & {by_shape['triangle']} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_layouts.tex").write_text("\n".join(tex) + "\n")
    return {"layouts": LAYOUTS}


# ---------------------------------------------------------------------------
# Table: ZoomEye (EMNLP 2025) baseline on the 208-case expanded benchmark,
# compared against the direct-prompt and SAM3+recompute baselines on the
# SAME cases for a fair, matched comparison.
# ---------------------------------------------------------------------------
ORIGINAL_LAYOUTS_FOR_80CASE = {"L0_diagonal", "L1_horizontal_spread", "L2_vertical_spread", "L3_four_corners_ish"}


def table_zoomeye():
    path = RAW / "zoomeye_baseline.jsonl"
    if not path.exists():
        return None
    df_full = load_jsonl(path)
    df_full = df_full[df_full.status == "OK"]
    if len(df_full) == 0:
        return None
    # Also report the original-4-layout (n=80) subset for a clean, matched comparison
    # against Table 2's direct-prompt/SAM3 numbers, which predate the 4 added layouts.
    df80 = df_full[df_full.layout.isin(ORIGINAL_LAYOUTS_FOR_80CASE)]
    if len(df80) > 0:
        k80 = (df80.outcome == "CORRECT").sum()
        lo80, hi80 = wilson_ci(k80, len(df80))
    else:
        k80 = 0
        lo80, hi80 = float("nan"), float("nan")

    df = df_full
    n_total = len(df)
    k = (df.outcome == "CORRECT").sum()
    lo, hi = wilson_ci(k, n_total)

    hc = df[df.color == "yellow_high_contrast"]
    lc = df[df.color == "near_background_low_contrast"]
    k_hc, n_hc = (hc.outcome == "CORRECT").sum(), len(hc)
    k_lc, n_lc = (lc.outcome == "CORRECT").sum(), len(lc)
    lo_hc, hi_hc = wilson_ci(k_hc, n_hc)
    lo_lc, hi_lc = wilson_ci(k_lc, n_lc)

    n_error = (df.outcome == "ERROR").sum()

    out = {
        "n": n_total, "k": int(k), "rate": k / n_total if n_total else None,
        "ci": [lo, hi], "n_errors": int(n_error),
        "n_80case_subset": len(df80), "k_80case_subset": int(k80),
        "rate_80case_subset": (k80 / len(df80)) if len(df80) else None,
        "ci_80case_subset": [lo80, hi80],
        "high_contrast": {"n": int(n_hc), "k": int(k_hc), "rate": k_hc / n_hc if n_hc else None, "ci": [lo_hc, hi_hc]},
        "low_contrast": {"n": int(n_lc), "k": int(k_lc), "rate": k_lc / n_lc if n_lc else None, "ci": [lo_lc, hi_lc]},
    }
    (AGG / "table_zoomeye.json").write_text(json.dumps(out, indent=2, default=str))

    tex = [r"\begin{tabular}{p{4.8cm}ccc}", r"\toprule",
           r"Method & $n$ & Overall & High-contrast \\", r"\midrule",
           f"ZoomEye~\\cite{{zoomeye}} (Qwen2.5-VL-3B backbone), "
           f"80-case subset & {len(df80)} & {pct_tex(k80/len(df80)) if len(df80) else 'n/a'} "
           f"{fmt_ci(lo80,hi80)} & -- \\\\",
           f"ZoomEye~\\cite{{zoomeye}} (Qwen2.5-VL-3B backbone), "
           f"208-case set & {n_total} & "
           f"{pct_tex(k/n_total)} {fmt_ci(lo,hi)} & {pct_tex(k_hc/n_hc)} {fmt_ci(lo_hc,hi_hc)} \\\\",
           r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_zoomeye.tex").write_text("\n".join(tex) + "\n")
    return out



# ---------------------------------------------------------------------------
# Table: ActiveScope (ICML 2026) vs matched direct answering, both on Qwen3-VL-4B-Instruct
# (different backbone from the Qwen2.5-VL experiments: the official ActiveScope release targets Qwen3-VL).
# ---------------------------------------------------------------------------
def table_activescope():
    path = RAW / "activescope_baseline.jsonl"
    if not path.exists():
        return None
    df = load_jsonl(path)
    n_err = int((df.status == "ERROR").sum())
    df = df[df.status == "OK"]
    if len(df) == 0:
        return None
    def block(d):
        n = len(d)
        kd, ka = (d.outcome_direct == "CORRECT").sum(), (d.outcome_activescope == "CORRECT").sum()
        only_a = ((d.outcome_direct != "CORRECT") & (d.outcome_activescope == "CORRECT")).sum()
        only_d = ((d.outcome_direct == "CORRECT") & (d.outcome_activescope != "CORRECT")).sum()
        return {"n": n, "k_direct": int(kd), "k_activescope": int(ka),
                "ci_direct": wilson_ci(kd, n), "ci_activescope": wilson_ci(ka, n),
                "only_activescope_correct": int(only_a), "only_direct_correct": int(only_d),
                "mcnemar_p": mcnemar_p(only_a, only_d)}
    hc = df[df.color == "yellow_high_contrast"]
    lc = df[df.color == "near_background_low_contrast"]
    out = {"n_errors": n_err, "overall": block(df), "high_contrast": block(hc), "low_contrast": block(lc)}
    (AGG / "table_activescope.json").write_text(json.dumps(out, indent=2, default=str))
    tex = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"Method (Qwen3-VL-4B) & $n$ & Overall & High-contrast & Low-contrast \\", r"\midrule"]
    for label, k, ci_ in [("Direct answer", "k_direct", "ci_direct"),
                          ("ActiveScope~\\cite{activescope}", "k_activescope", "ci_activescope")]:
        cells = []
        for key in ["overall", "high_contrast", "low_contrast"]:
            b = out[key]
            lo, hi = b[ci_]
            cells.append(f"{pct_tex(b[k]/b['n'])} {fmt_ci(lo,hi)}")
        tex.append(f"{label} & {out['overall']['n']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_activescope.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Table: DeepEyes-7B (RL-trained "thinking with images", Apache-2.0) on the 208 cases. 7B Qwen2.5-VL-based:
# NOT the same backbone/size as the 3B direct baseline; the paired comparison is descriptive only.
# ---------------------------------------------------------------------------
def table_deepeyes():
    path = RAW / "deepeyes_baseline.jsonl"
    if not path.exists():
        return None
    df = load_jsonl(path)
    n_err = int((df.status == "ERROR").sum())
    df = df[df.status == "OK"]
    if len(df) == 0:
        return None
    base = load_jsonl(RAW / "grounding_ablation.jsonl")
    base = base[base.status == "OK"][["row_id", "outcome_ungrounded"]]
    m = df.merge(base, on="row_id", how="inner")
    def block(d):
        n = len(d)
        k = (d.outcome == "CORRECT").sum()
        kb = (d.outcome_ungrounded == "CORRECT").sum()
        only_de = ((d.outcome_ungrounded != "CORRECT") & (d.outcome == "CORRECT")).sum()
        only_b = ((d.outcome_ungrounded == "CORRECT") & (d.outcome != "CORRECT")).sum()
        return {"n": n, "k_deepeyes": int(k), "k_qwen3b_direct": int(kb),
                "ci_deepeyes": wilson_ci(k, n), "ci_qwen3b_direct": wilson_ci(kb, n),
                "only_deepeyes_correct": int(only_de), "only_qwen3b_correct": int(only_b),
                "mcnemar_p": mcnemar_p(only_de, only_b)}
    hc = m[m.color == "yellow_high_contrast"]; lc = m[m.color == "near_background_low_contrast"]
    out = {"n_errors": n_err, "overall": block(m), "high_contrast": block(hc), "low_contrast": block(lc),
           "tool_call_rate": float((df.n_tool_calls > 0).mean()),
           "no_answer_rate": float((df.outcome == "NO_ANSWER").mean())}
    (AGG / "table_deepeyes.json").write_text(json.dumps(out, indent=2, default=str))
    tex = [r"\begin{tabular}{lcccc}", r"\toprule",
           r"Method & $n$ & Overall & High-contrast & Low-contrast \\", r"\midrule"]
    for label, k, ci_ in [("Qwen2.5-VL-3B direct", "k_qwen3b_direct", "ci_qwen3b_direct"),
                          ("DeepEyes-7B~\\cite{deepeyes}", "k_deepeyes", "ci_deepeyes")]:
        cells = []
        for key in ["overall", "high_contrast", "low_contrast"]:
            b = out[key]; lo, hi = b[ci_]
            cells.append(f"{pct_tex(b[k]/b['n'])} {fmt_ci(lo,hi)}")
        tex.append(f"{label} & {out['overall']['n']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_deepeyes.tex").write_text("\n".join(tex) + "\n")
    return out


# ---------------------------------------------------------------------------
# Unified table of all published-method baselines on the same 208 cases (+ paired comparisons vs matched controls)
# ---------------------------------------------------------------------------
def _rate(rows, col, color=None):
    d = rows if color is None else rows[rows.color == color]
    n = len(d); k = int((d[col] == "CORRECT").sum()); lo, hi = wilson_ci(k, n)
    return {"n": n, "k": k, "rate": k / n if n else None, "ci": [lo, hi]}


def _paired(a, b):
    """McNemar on rows aligned by row_id: a = treatment outcome Series, b = control outcome Series."""
    only_a = int(((a == "CORRECT") & (b != "CORRECT")).sum()); only_b = int(((a != "CORRECT") & (b == "CORRECT")).sum())
    return {"only_method_correct": only_a, "only_control_correct": only_b, "mcnemar_p": mcnemar_p(only_a, only_b)}


def table_all_methods():
    def ok(name):
        p = RAW / name
        if not p.exists(): return None
        d = load_jsonl(p); return d[d.status == "OK"].set_index("row_id", drop=False)
    entries, paired = [], {}
    base3b = ok("grounding_ablation.jsonl")
    if base3b is not None:
        base3b = base3b.rename(columns={"outcome_ungrounded": "outcome"})
        entries.append(("Qwen2.5-VL-3B direct (control)", "Qwen2.5-VL-3B", base3b))
    zy = ok("zoomeye_baseline.jsonl")
    if zy is not None: entries.append(("ZoomEye", "Qwen2.5-VL-3B", zy)); paired["ZoomEye vs 3B direct"] = _paired(zy.outcome, base3b.outcome.reindex(zy.index))
    q = ok("qzoom_baseline.jsonl")
    if q is not None:
        entries.append(("Q-Zoom (ROI re-decode on)", "Q-Zoom-Qwen2.5-VL-3B (fine-tuned)", q.rename(columns={"outcome_qzoom": "outcome"})))
        entries.append(("Q-Zoom checkpoint, ROI off (control)", "Q-Zoom-Qwen2.5-VL-3B (fine-tuned)", q.rename(columns={"outcome_vanilla": "outcome"})))
        paired["Q-Zoom ROI on vs off (same weights)"] = _paired(q.outcome_qzoom, q.outcome_vanilla)
    vf = ok("visual_funnel_baseline.jsonl")
    if vf is not None:
        entries.append(("Visual Funnel", "Qwen2.5-VL-3B (256-token cap)", vf.rename(columns={"outcome_vf": "outcome"})))
        entries.append(("Visual Funnel 'original' answer (control)", "Qwen2.5-VL-3B (256-token cap)", vf.rename(columns={"outcome_original": "outcome"})))
        paired["Visual Funnel vs its original (same backbone/cap)"] = _paired(vf.outcome_vf, vf.outcome_original)
    ad = ok("adaptvision_baseline.jsonl")
    if ad is not None: entries.append(("AdaptVision-7B", "Qwen2.5-VL-7B (RL-trained)", ad)); paired["AdaptVision-7B vs 3B direct (7B vs 3B)"] = _paired(ad.outcome, base3b.outcome.reindex(ad.index))
    de = ok("deepeyes_baseline.jsonl")
    if de is not None: entries.append(("DeepEyes-7B", "Qwen2.5-VL-7B (RL-trained)", de)); paired["DeepEyes-7B vs 3B direct (7B vs 3B)"] = _paired(de.outcome, base3b.outcome.reindex(de.index))
    asc = ok("activescope_baseline.jsonl")
    if asc is not None:
        entries.append(("Qwen3-VL-4B direct (control)", "Qwen3-VL-4B", asc.rename(columns={"outcome_direct": "outcome"})))
        entries.append(("ActiveScope", "Qwen3-VL-4B", asc.rename(columns={"outcome_activescope": "outcome"})))
        paired["ActiveScope vs Qwen3-VL-4B direct"] = _paired(asc.outcome_activescope, asc.outcome_direct)
    eg = ok("egg_baseline.jsonl")
    if eg is not None:
        entries.append(("LLaVA-1.6-Mistral-7B direct (control)", "LLaVA-1.6-Mistral-7B", eg.rename(columns={"direct_outcome": "outcome_d"}).assign(outcome=eg.direct_outcome)))
        entries.append(("Entropy-Gradient Grounding", "LLaVA-1.6-Mistral-7B", eg))
        paired["Entropy-Gradient Grounding vs LLaVA-1.6 direct (same weights)"] = _paired(eg.outcome, eg.direct_outcome)
    # newer methods: (file stem, label, backbone, control label or None) -- control = same checkpoint without the method's refinement (direct_outcome)
    for stem, label, bb, ctl in [("hide", "HiDe", "Qwen2.5-VL-7B", "Qwen2.5-VL-7B direct (control)"), ("zoomrefine", "Zoom-Refine", "InternVL3-8B", "InternVL3-8B stage-1 (control)"),
                                  ("vicrop", "ViCrop", "Qwen2.5-VL-3B", "Qwen2.5-VL-3B, no crop (ViCrop control)"), ("grit", "GRIT", "GRIT-Qwen2.5-VL-3B", "GRIT checkpoint, no grounding (control)"),
                                  ("dyfo", "DyFo", "Qwen2-VL-7B", "Qwen2-VL-7B direct (control)"), ("cof", "Chain-of-Focus", "Qwen2.5-VL-7B (RL)", None),
                                  ("minio3", "Mini-o3", "Qwen2.5-VL-7B (RL)", None), ("thyme", "Thyme", "Qwen2.5-VL-7B (RL)", "Thyme checkpoint, plain chat (control)"),
                                  ("pixelreasoner", "Pixel Reasoner", "Qwen2.5-VL-7B (RL)", "Pixel Reasoner checkpoint, no tools (control)"), ("visionthink", "VisionThink", "Qwen2.5-VL-7B (RL)", "VisionThink, downsampled only (control)")]:
        dd = ok(f"{stem}_baseline.jsonl")
        if dd is None or len(dd) < 208: continue
        if ctl and "direct_outcome" in dd:
            entries.append((ctl, bb, dd.assign(outcome=dd.direct_outcome))); entries.append((label, bb, dd)); paired[f"{label} vs its control"] = _paired(dd.outcome, dd.direct_outcome)
            if "fullres_outcome" in dd: entries.append(("VisionThink, always full resolution (reference)", bb, dd.assign(outcome=dd.fullres_outcome))); paired["VisionThink vs always-full-res"] = _paired(dd.outcome, dd.fullres_outcome)
        else:
            entries.append((label, bb, dd))
    v0, v1 = ok("vstar_baseline.jsonl"), ok("vstar_forced_search_baseline.jsonl")
    if v0 is not None: entries.append(("V*/SEAL (search never triggered)", "LLaVA-1.5-7B-based", v0))
    if v1 is not None:
        entries.append(("V*/SEAL, search forced", "LLaVA-1.5-7B-based", v1))
        if v0 is not None: paired["V* forced search vs V* default"] = _paired(v1.outcome, v0.outcome.reindex(v1.index))
    rows = []
    for name, backbone, d in entries:
        rows.append({"method": name, "backbone": backbone, "overall": _rate(d, "outcome"),
                     "high_contrast": _rate(d, "outcome", "yellow_high_contrast"), "low_contrast": _rate(d, "outcome", "near_background_low_contrast")})
    out = {"rows": rows, "paired": paired}
    (AGG / "table_all_methods.json").write_text(json.dumps(out, indent=2, default=str))
    tex = [r"\begin{tabular}{p{3.6cm}p{2.6cm}ccc}", r"\toprule", r"Method & Backbone & Overall & High-contrast & Low-contrast \\", r"\midrule"]
    for r in rows:
        cells = [f"{pct_tex(r[k]['rate'])} {fmt_ci(*r[k]['ci'])}" for k in ("overall", "high_contrast", "low_contrast")]
        tex.append(f"{r['method']} & {r['backbone']} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "table_all_methods.tex").write_text("\n".join(tex) + "\n")
    return out

# ---------------------------------------------------------------------------
# Main summary
# ---------------------------------------------------------------------------
def main():
    summary = {
        "layouts": table_layouts(),
        "main_baselines": table_main_baselines(),
        "grounding_crossmodel": table_grounding_crossmodel(),
        "mark_density": table_mark_density(),
        "mark_style": table_mark_style(),
        "sam3_boundary": table_sam3_boundary(),
        "zoomeye": table_zoomeye(),
        "activescope": table_activescope(),
        "deepeyes": table_deepeyes(),
        "all_methods": table_all_methods(),
    }
    (AGG / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Wrote:")
    for p in sorted(AGG.glob("*.json")):
        print(" ", p)
    for p in sorted(TABLES.glob("*.tex")):
        print(" ", p)


if __name__ == "__main__":
    main()
