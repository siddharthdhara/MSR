"""A02: processor-level and encoder-level distance between the pre-edit and post-edit image (Qwen2.5-VL-3B), per ADS-Core case, vs. answer correctness.
Reports: L2 distance of pixel_values; max-token and decoy-token relative change of the vision-tower (merger) output; AUROC of each distance for predicting a CORRECT unmarked answer."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from sklearn.metrics import roc_auc_score
from scripts.marker_study import cases, render
from ads.scene_graph.layouts import make_layout_scene
from ads.scene_graph.render_variants import render_v
ROOT = Path(__file__).resolve().parents[1]; MID = "Qwen/Qwen2.5-VL-3B-Instruct"

def main():
    proc = AutoProcessor.from_pretrained(MID); model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MID, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    z = pd.read_json(ROOT / "results/raw/marker_study/qwen25vl_3b.jsonl", lines=True).drop_duplicates("row_id"); z = z[z.condition == "NONE"].set_index("case")
    rows = []
    @torch.no_grad()
    def feats(img):
        ip = proc.image_processor(images=[img], return_tensors="pt"); pv = ip["pixel_values"].to("cuda:0", torch.bfloat16); g = ip["image_grid_thw"].to("cuda:0")
        out = model.model.visual(pv, grid_thw=g); out = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out
        return ip["pixel_values"].float(), out.float()
    for c in cases():
        sc0 = make_layout_scene(c["layout"], seed=0); clean = render_v(sc0, c["rgb"]); edit = render_v(c["scene"], c["rgb"]); dec = c["scene"].objects[-1]
        pa, fa = feats(clean); pb, fb = feats(edit); rel = (fb - fa).norm(dim=-1) / fa.norm(dim=-1).clamp_min(1e-6)
        s = 504 / 512; col, row = int(((dec.cx) * s) // 28), int(((dec.cy) * s) // 28); t = min(rel.numel() - 1, row * 18 + col)
        rows.append({"case": c["rid"], "color": c["cname"], "size": c["size"], "pix_l2": float((pa - pb).norm()), "max_tok_rel": float(rel.max()), "decoy_tok_rel": float(rel[t]), "n_tok_changed_gt1pct": int((rel > 0.01).sum()),
                     "correct": int(z.loc[c["rid"]].outcome == "CORRECT")})
    d = pd.DataFrame(rows); out = {"n": len(d), "min_pix_l2": float(d.pix_l2.min()), "min_decoy_tok_rel": float(d.decoy_tok_rel.min()), "frac_decoy_tok_rel_lt_5pct": float((d.decoy_tok_rel < 0.05).mean())}
    for k in ("pix_l2", "max_tok_rel", "decoy_tok_rel"):
        h = d[d.color == "yellow_high_contrast"]; out[f"auroc_{k}_hc"] = float(roc_auc_score(h.correct, h[k])) if h.correct.nunique() > 1 else None
    out["by_size_hc"] = {int(s): {"decoy_tok_rel_median": float(g.decoy_tok_rel.median()), "correct_rate": float(g.correct.mean())} for s, g in d[d.color == "yellow_high_contrast"].groupby("size")}
    out["by_size_lc"] = {int(s): {"decoy_tok_rel_median": float(g.decoy_tok_rel.median()), "correct_rate": float(g.correct.mean())} for s, g in d[d.color != "yellow_high_contrast"].groupby("size")}
    (ROOT / "results/aggregated/a02_encoder_distance.json").write_text(json.dumps(out, indent=1)); d.to_json(ROOT / "results/raw/a02_encoder_distance.jsonl", orient="records", lines=True); print(json.dumps(out)[:600])

if __name__ == "__main__": main()
