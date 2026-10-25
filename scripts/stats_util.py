"""Shared statistics helpers (Wilson CI, exact McNemar, Holm). Same definitions as scripts/aggregate.py."""
from __future__ import annotations
import scipy.stats as st

def wilson(k, n):
    if n == 0: return (float("nan"), float("nan"))
    r = st.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson"); return (r.low, r.high)

def mcnemar(a_correct, b_correct):
    """a,b: boolean arrays aligned by case. returns (only_a, only_b, exact two-sided p)"""
    oa = int(((a_correct) & (~b_correct)).sum()); ob = int(((~a_correct) & (b_correct)).sum())
    p = float("nan") if oa + ob == 0 else st.binomtest(oa, oa + ob, 0.5).pvalue
    return oa, ob, p

def holm(pvals: dict):
    items = sorted(((k, v) for k, v in pvals.items() if v == v), key=lambda kv: kv[1]); m = len(items); out = {}; prev = 0.0
    for i, (k, v) in enumerate(items):
        prev = max(prev, min(1.0, (m - i) * v)); out[k] = prev
    return out

def pct_tex(x): return f"{x*100:.1f}\\%"
def fmt_p(p):
    if p != p: return "n/a"
    return f"{p:.1e}" if p < 1e-4 else f"{p:.4f}"
