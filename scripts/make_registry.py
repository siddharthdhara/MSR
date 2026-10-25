"""Candidate registry table (supplement): every 2024-2026 candidate found, with status. Status for run methods is derived from audit_methods.json."""
from __future__ import annotations
import json, csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
AM = json.loads((ROOT / "results/aggregated/audit_methods.json").read_text()); RUN = {r["method"].split(" (")[0] for r in AM["rows"]}
RUN_ALIAS = {"V*/SEAL": "V*", "Entropy-Gradient Grounding": "EGG"}
# (name, cite, status, reason)  status: Run / Not run / N/A / Blocked
EXTRA = [
 ("DeepEyes-7B", "deepeyes", "Run", ""), ("AdaptVision-7B", "adaptvision", "Run", ""),
 ("Set-of-Mark prompting", "som", "Re-implemented", "our marker conditions (boxes from SAM3) are SoM-style; the original pipeline needs GPT-4V + SEEM/SAM"),
 ("DC$^2$ / HR-Bench", "dcc", "Not run", "LLaVA-1.5 training-free framework, no licence; not attempted for time"),
 ("Visual-ARFT", "", "Not run", "checkpoint availability unclear; agentic tool eval not set up"),
 ("SoM-LLaVA", "", "Not run", "LLaVA-1.5 fine-tuned to read marks; candidate for follow-up"),
 ("Visual Sketchpad", "", "N/A", "requires GPT-4o API"),
 ("Scaffold prompting", "", "N/A", "requires GPT-4V API"),
 ("Rex-Thinker", "", "N/A", "referring-object detector with custom licence; outputs boxes, not answers"),
 ("Dyslexify, SamplingTAR, DPS, SceneTAP", "", "N/A", "CLIP concept localization, typographic or scene-text attacks; not single-image VQA methods"),
 ("ClearVQA / Ask-LLaVA", "", "N/A", "clarification-question task; checkpoint id not verified"),
 ("ACTIVE-o3", "activeo3", "N/A", "repo only demos box prediction plus grounding; no crop-then-answer VQA pipeline; weights only on ModelScope; no LICENSE file"),
 ("Ground-R1", "groundr1", "Blocked", "no LICENSE file and no documented released checkpoint"),
 ("BCEA", "", "Blocked", "no public code found"),
 ("LensVLM", "", "N/A", "specific to rendered-text expansion"),
 ("ZoomEarth", "", "N/A", "geospatial"),
 ("RACQUET, Ref-Adv, VQ-FocusAmbiguity, Focus-Ambiguity, GREx/ReLA, RIO-Bench, EVICT, SAM3-I, Steal the Patch Size, Do You See Me, Chameleon", "", "N/A", "datasets, diagnostics or attacks, not runnable answer-producing methods for our question"),
]
def esc(s): return s.replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")
rows = []
for r in AM["rows"]:
    if r["method"] == "V*/SEAL (search forced)": continue
    rows.append((r["method"].replace(" (search never triggered)", ""), r["cite"], "Run" + ("" if r["complete"] else f" (partial, $n{{=}}{r['n_rows']}$)"), r["backbone"]))
tex = [r"\begingroup\scriptsize\begin{longtable}{@{}p{4.6cm}p{2.4cm}p{9cm}@{}}", r"\caption{Candidates and status.}\label{tab:registry}\\", r"\toprule", r"Method & Status & Backbone / reason \\", r"\midrule", r"\endhead"]
for n, c, s, why in rows: tex.append(f"{esc(n)}" + (f"~\\cite{{{c}}}" if c else "") + f" & {s} & {esc(why)} \\\\")
done = {n for n, *_ in rows}
for n, c, s, why in EXTRA:
    if n in ("DeepEyes-7B", "AdaptVision-7B"): continue
    tex.append(f"{n if '$' in n else esc(n)}" + (f"~\\cite{{{c}}}" if c else "") + f" & {s} & {esc(why)} \\\\")
tex += [r"\bottomrule", r"\end{longtable}\endgroup"]
(ROOT / "results/tables/table_registry.tex").write_text("\n".join(tex) + "\n"); print(len(rows) + len(EXTRA), "rows")
